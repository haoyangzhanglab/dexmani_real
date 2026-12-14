"""有界局部 EEF 跟随；返回下一条目标，不表示到达输入位姿。"""

from dataclasses import dataclass
from math import isfinite
from typing import cast

import numpy as np
from scipy.optimize import least_squares

from dexmani_real.geometry.kinematics import ArmFK
from dexmani_real.geometry.pose import XYZW_TO_WXYZ, Pose
from dexmani_real.geometry.robot_model import (
    ARM_DOF,
    PositionLimitError,
    arm_reference_from_feedback,
    validate_arm_target,
)
from dexmani_real.robot.commands import CommandSubmission

JOINT_SCALE = np.sqrt([4.0, 1.8, 1.2, 0.6, 0.6, 0.9, 0.35])
POSITION_SCALE_M = 0.3
TASK_SCALE = np.array([1 / POSITION_SCALE_M] * 3 + [1.0] * 3)
CONTINUITY_WEIGHT = 0.03
ANCHOR_WEIGHT = 0.03
REFERENCE_WEIGHT = np.hypot(CONTINUITY_WEIGHT, ANCHOR_WEIGHT)
JOINT_WEIGHTS = REFERENCE_WEIGHT * JOINT_SCALE
JOINT_JACOBIAN = np.diag(JOINT_WEIGHTS)
MAX_EVALUATIONS = 30
# TRF 将边界初值内移约 1e-10，允许相应的目标函数舍入量。
OBJECTIVE_ROUNDOFF = 1e-9
POSE_PROGRESS_ROUNDOFF = 1e-9
SINGULARITY_EPSILON = 1e-12


class IKReferenceError(RuntimeError):
    """参考无法支持本段继续运动；调用方须终段。"""


@dataclass(kw_only=True)
class IKResult:
    qpos: np.ndarray | None
    reason: str | None = None
    diagnostics: dict | None = None


@dataclass(frozen=True)
class IKReference:
    """调用方持有的已提交参考，准备与求解不更新它。"""

    command: np.ndarray
    anchor: np.ndarray
    submitted_ns: int

    @classmethod
    def from_submission(cls, submission: CommandSubmission, anchor: np.ndarray):
        """由已提交的臂目标和邮箱发布时间推进参考，不使用求解时刻或手部回执。"""
        return cls(cast(np.ndarray, submission.command.arm_qpos), anchor, cast(int, submission.arm_published_ns))


@dataclass(frozen=True, slots=True)
class IKStep:
    """一次求解的输入。速度界从已提交的目标起算，实测关节只在首拍作为起点。"""

    measured: np.ndarray
    command: np.ndarray
    anchor: np.ndarray
    dt_s: float


class IKSolver:
    def __init__(self, config):
        arm, environment = config.arm, config.environment
        target_speed = np.deg2rad(config.motion.ik_target_speed_deg_s)
        device_speed = arm.max_joint_velocity_rad_per_s
        if not isfinite(target_speed) or target_speed <= 0:
            raise ValueError("ik_target_speed_deg_s must be finite and positive")
        self.speed = min(target_speed, device_speed)
        self.limits = np.column_stack((arm.joint_limit_lower, arm.joint_limit_upper))
        self.workspace = environment.workspace.as_array()
        tolerance = environment.eef_workspace_tolerance_m
        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("eef_workspace_tolerance_m must be finite and non-negative")
        self.workspace_with_tolerance = self.workspace + (-tolerance, tolerance)
        self.fk = ArmFK()
        model = self.fk.model
        lower, upper = model.lowerPositionLimit, model.upperPositionLimit
        if not np.isfinite((lower, upper)).all() or np.any(lower >= upper):
            raise ValueError("arm model requires finite ordered joint limits")
        if np.any(self.limits[:, 0] < lower - 1e-5) or np.any(self.limits[:, 1] > upper + 1e-5):
            raise ValueError("operational limits exceed model limits")

    def measured_reference(self, qpos: np.ndarray) -> np.ndarray:
        """有限但越限的实测终止本段；格式与数值错误继续传播。"""
        try:
            return arm_reference_from_feedback(qpos, *self.limits.T)
        except PositionLimitError as exc:
            raise IKReferenceError("measured arm outside operational limits") from exc

    def prepare_step(
        self, previous: IKReference | None, measured: np.ndarray, *, control_ns: int, period_s: float
    ) -> IKStep:
        """首拍在实测位置锚定。后续从上次提交计时，速度预算最多一个周期。"""
        measured = self.measured_reference(measured)
        if previous is None:
            return IKStep(measured, measured, measured, period_s)
        elapsed_s = (control_ns - previous.submitted_ns) * 1e-9
        return IKStep(measured, previous.command, previous.anchor, min(elapsed_s, period_s))

    def eef_pose(self, qpos: np.ndarray) -> Pose:
        """基座系中的 URDF 末端位姿。"""
        transform = self.fk.forward(qpos)
        quat = self.fk.pin.Quaternion(transform[:3, :3]).coeffs()
        return Pose(transform[:3, 3], quat[XYZW_TO_WXYZ])

    def _bounds(self, step: IKStep) -> tuple[np.ndarray, np.ndarray]:
        if not isfinite(step.dt_s) or step.dt_s < 0:
            raise IKReferenceError("IK time step must be finite and non-negative")
        delta = self.speed * step.dt_s
        lower = np.maximum(self.limits[:, 0], step.command - delta)
        upper = np.minimum(self.limits[:, 1], step.command + delta)
        if np.any(lower > upper) or (step.dt_s > 0 and np.any(lower == upper)):
            raise IKReferenceError("IK feasible range unavailable")
        return lower, upper

    def _linearize(self, q, goal, reference):
        pin, model, data = self.fk.pin, self.fk.model, self.fk.data
        frame = self.fk.eef_frame_id
        pin.computeJointJacobians(model, data, q)
        transform = pin.updateFramePlacement(model, data, frame)
        local = pin.getFrameJacobian(model, data, frame, pin.ReferenceFrame.LOCAL)
        error = transform.actInv(goal)
        residual = np.empty(6 + ARM_DOF)
        residual[:6] = TASK_SCALE * pin.log6(error).vector
        residual[6:] = JOINT_WEIGHTS * (q - reference)
        jacobian = np.empty((6 + ARM_DOF, ARM_DOF))
        jacobian[:6] = -TASK_SCALE[:, None] * (pin.Jlog6(error.inverse()) @ local)
        jacobian[6:] = JOINT_JACOBIAN
        if not np.isfinite(residual).all() or not np.isfinite(jacobian).all():
            raise ValueError("non-finite IK residual/Jacobian")
        return residual, jacobian, transform.translation.copy(), local

    def solve(self, target: Pose, step: IKStep, *, trace: bool = False) -> IKResult:
        lower, upper = self._bounds(step)
        command = step.command
        pin = self.fk.pin
        goal = pin.SE3(pin.Quaternion(*target.q).matrix(), target.p)
        reference = (CONTINUITY_WEIGHT**2 * command + ANCHOR_WEIGHT**2 * step.anchor) / REFERENCE_WEIGHT**2
        cached_key = command.tobytes()
        cached_value = self._linearize(command, goal, reference)

        def evaluate(q):
            nonlocal cached_key, cached_value
            key = q.tobytes()
            if key != cached_key:
                cached_value = self._linearize(q, goal, reference)
                cached_key = key
            return cached_value

        initial, _, start_position, local = cached_value
        initial_cost = initial @ initial
        q = command
        status = None
        result = None
        if step.dt_s > 0:
            result = least_squares(
                lambda x: evaluate(x)[0],
                command,
                jac=lambda x: evaluate(x)[1],
                bounds=(lower, upper),
                method="trf",
                tr_solver="exact",
                max_nfev=MAX_EVALUATIONS,
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
            )
            status = int(result.status)
            if status < 0:
                raise RuntimeError(f"IK optimizer failed: {result.message}")
            if not isfinite(result.optimality):
                raise RuntimeError("IK optimizer returned non-finite optimality")
            q = result.x

        # 固定边界已包含操作限位；一次检查覆盖最终数值和全部关节约束。
        validate_arm_target(q, lower, upper)
        final, _, position, _ = evaluate(q)
        if final @ final > initial_cost + OBJECTIVE_ROUNDOFF * max(1.0, initial_cost):
            raise RuntimeError("IK objective increased")

        # 达到求解预算时允许部分进展，但末端误差不能增加。正常收敛只在记录时计算诊断。
        if trace or status == 0:
            initial_pose_error = float(
                np.hypot(np.linalg.norm(start_position - target.p) / POSITION_SCALE_M, np.linalg.norm(initial[3:6]))
            )
            position_error = float(np.linalg.norm(position - target.p))
            rotation_error = float(np.linalg.norm(final[3:6]))
            final_pose_error = float(np.hypot(position_error / POSITION_SCALE_M, rotation_error))
        diagnostics = None
        if trace:
            singular = np.linalg.svd(TASK_SCALE[:, None] * local, compute_uv=False)
            sigma_min = float(singular[-1])
            condition = (
                singular[0] / sigma_min
                if sigma_min > SINGULARITY_EPSILON
                else max(singular[0], 1.0) / SINGULARITY_EPSILON
            )
            diagnostics = {
                "termination": "no_step" if result is None else "max_nfev" if status == 0 else "converged",
                "status": status,
                "nfev": int(result.nfev) if result is not None else 0,
                "optimality": float(result.optimality) if result is not None else None,
                "position_error_m": position_error,
                "rotation_error_rad": rotation_error,
                "initial_pose_error": initial_pose_error,
                "final_pose_error": final_pose_error,
                "min_singular_value": sigma_min,
                "condition_number": float(condition),
            }
        if status == 0 and final_pose_error > initial_pose_error + POSE_PROGRESS_ROUNDOFF:
            reason = "ik_pose_error_increased"
        elif np.any(position < self.workspace_with_tolerance[:, 0]) or np.any(
            position > self.workspace_with_tolerance[:, 1]
        ):
            reason = "final_eef_workspace"
        else:
            return IKResult(qpos=q.copy(), diagnostics=diagnostics)
        return IKResult(qpos=None, reason=reason, diagnostics=diagnostics)
