"""有界局部 EEF 跟随；返回下一条目标，不表示到达输入位姿。"""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import least_squares

from dexmani_real.config.control import MotionConfig
from dexmani_real.geometry.kinematics import ArmFK
from dexmani_real.geometry.pose import Pose
from dexmani_real.robot.commands import (
    PositionLimitError,
    arm_reference_from_feedback,
    validate_arm_target,
)

JOINT_SCALE = np.sqrt([4.0, 1.8, 1.2, 0.6, 0.6, 0.9, 0.35])
TASK_SCALE = np.array([1 / 0.3] * 3 + [1.0] * 3)
CONTINUITY_WEIGHT = 0.03
ANCHOR_WEIGHT = 0.03
MAX_EVALUATIONS = 30
# TRF 将边界初值内移约 1e-10，允许相应的目标函数舍入量。
OBJECTIVE_ROUNDOFF = 1e-9
POSE_PROGRESS_ROUNDOFF = 1e-9
SINGULARITY_EPSILON = 1e-12


class IKReferenceError(RuntimeError):
    """参考无法支持本段继续运动；调用方须终段。"""


@dataclass(frozen=True)
class IKDiagnostics:
    """本次 IK 质量诊断；不代表机器人已经到达目标。"""

    termination: str
    status: int | None
    nfev: int
    optimality: float | None
    position_error_m: float
    rotation_error_rad: float
    initial_pose_error: float
    final_pose_error: float
    min_singular_value: float
    condition_number: float
    regularization_scale: float


@dataclass(kw_only=True)
class IKResult:
    qpos: np.ndarray | None
    reason: str = ""
    diagnostics: IKDiagnostics | None = None


@dataclass(frozen=True)
class IKReference:
    """调用方持有的已提交参考，准备与求解不更新它。"""

    command: np.ndarray
    anchor: np.ndarray
    submitted_ns: int


def jacobian_singularity_metrics(jacobian: np.ndarray) -> tuple[float, float]:
    """返回 6D 任务雅可比的最小奇异值与条件数。"""
    matrix = np.asarray(jacobian, dtype=np.float64)
    if matrix.shape != (6, 7):
        raise ValueError("task Jacobian must have shape (6, 7)")
    if not np.isfinite(matrix).all():
        raise ValueError("task Jacobian must contain only finite values")
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    sigma_min = float(singular_values[-1])
    if sigma_min <= SINGULARITY_EPSILON:
        condition_number = float(max(singular_values[0], 1.0) / SINGULARITY_EPSILON)
    else:
        condition_number = float(singular_values[0] / sigma_min)
    return sigma_min, condition_number


def singularity_regularization_scale(
    sigma_min: float,
    *,
    threshold: float,
    max_scale: float,
) -> float:
    """接近奇异位形时提高关节连续性正则，不改变硬运动边界。"""
    if not isfinite(sigma_min) or sigma_min < 0:
        raise ValueError("minimum singular value must be finite and non-negative")
    if not isfinite(threshold) or threshold <= 0:
        raise ValueError("singularity threshold must be finite and positive")
    if not isfinite(max_scale) or max_scale < 1:
        raise ValueError("maximum regularization scale must be finite and >= 1")
    if sigma_min >= threshold:
        return 1.0
    if sigma_min == 0 or sigma_min <= threshold / np.sqrt(max_scale):
        return max_scale
    return min(max_scale, (threshold / sigma_min) ** 2)


def classify_termination(status: int | None) -> str:
    """准确区分正常收敛、达到评估上限和优化器失败。"""
    if status is None:
        return "no_step"
    if status < 0:
        return "failed"
    if status == 0:
        return "max_nfev"
    return "converged"


class IKSolver:
    def __init__(
        self,
        arm,
        environment,
        *,
        target_speed,
        singularity_sigma_threshold: float = MotionConfig.ik_singularity_sigma_threshold,
        singularity_max_regularization_scale: float = MotionConfig.ik_singularity_max_regularization_scale,
    ):
        device_speed = arm.max_joint_velocity_rad_per_s
        if not all(np.isfinite(v) and v > 0 for v in (target_speed, device_speed)):
            raise ValueError("IK speeds must be finite and positive")
        if (
            not isfinite(singularity_sigma_threshold)
            or singularity_sigma_threshold <= 0
        ):
            raise ValueError("IK singularity threshold must be finite and positive")
        if (
            not isfinite(singularity_max_regularization_scale)
            or singularity_max_regularization_scale < 1
        ):
            raise ValueError("IK maximum regularization scale must be finite and >= 1")
        self.speed = min(target_speed, device_speed)
        self.singularity_sigma_threshold = singularity_sigma_threshold
        self.singularity_max_regularization_scale = singularity_max_regularization_scale
        self.limits = np.column_stack((arm.joint_limit_lower, arm.joint_limit_upper))
        self.workspace = environment.workspace.as_array()
        tolerance = environment.eef_workspace_tolerance_m
        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError(
                "eef_workspace_tolerance_m must be finite and non-negative"
            )
        self.workspace_with_tolerance = self.workspace + (-tolerance, tolerance)
        self.fk = ArmFK()
        model = self.fk.model
        model_limits = np.column_stack(
            (model.lowerPositionLimit, model.upperPositionLimit)
        )
        for limits in (self.limits, model_limits):
            if (
                limits.shape != (7, 2)
                or not np.isfinite(limits).all()
                or np.any(limits[:, 0] >= limits[:, 1])
            ):
                raise ValueError("IK requires finite ordered joint limits")
        if np.any(self.limits[:, 0] < model.lowerPositionLimit - 1e-5) or np.any(
            self.limits[:, 1] > model.upperPositionLimit + 1e-5
        ):
            raise ValueError("operational limits exceed model limits")

    def measured_reference(self, qpos: np.ndarray) -> np.ndarray:
        """有限但越限的实测终止本段；格式与数值错误继续传播。"""
        try:
            return arm_reference_from_feedback(qpos, *self.limits.T)
        except PositionLimitError as exc:
            raise IKReferenceError("measured arm outside operational limits") from exc

    def compute_eef_pose_base(self, qpos: np.ndarray) -> Pose:
        transform = self.fk.forward(qpos)
        return Pose(
            transform[:3, 3],
            self.fk.pin.Quaternion(transform[:3, :3]).coeffs()[[3, 0, 1, 2]],
        )

    def bounds(self, command: np.ndarray, *, h: float) -> tuple[np.ndarray, np.ndarray]:
        if not isfinite(h) or h < 0:
            raise IKReferenceError("IK time step must be finite and non-negative")
        step = self.speed * h
        lower = np.maximum(self.limits[:, 0], command - step)
        upper = np.minimum(self.limits[:, 1], command + step)
        if np.any(lower > upper) or (h > 0 and np.any(lower == upper)):
            raise IKReferenceError("IK feasible range unavailable")
        return lower, upper

    def _frame_geometry(self, q, goal):
        pin, model, data = self.fk.pin, self.fk.model, self.fk.data
        frame = self.fk.eef_frame_id
        pin.computeJointJacobians(model, data, q)
        transform = pin.updateFramePlacement(model, data, frame)
        local = pin.getFrameJacobian(model, data, frame, pin.ReferenceFrame.LOCAL)
        return transform.actInv(goal), local, transform.translation.copy()

    def _linearize(self, q, reference, joint_weights, joint_jacobian, error, local):
        pin = self.fk.pin
        residual = np.empty(13)
        residual[:6] = TASK_SCALE * pin.log6(error).vector
        residual[6:] = joint_weights * (q - reference)
        jacobian = np.empty((13, 7))
        jacobian[:6] = -TASK_SCALE[:, None] * (pin.Jlog6(error.inverse()) @ local)
        jacobian[6:] = joint_jacobian
        if not np.isfinite(residual).all() or not np.isfinite(jacobian).all():
            raise ValueError("non-finite IK residual/Jacobian")
        return residual, jacobian

    def residual_and_jacobian(self, q, goal, reference, weight):
        error, local, _ = self._frame_geometry(q, goal)
        weights = weight * JOINT_SCALE
        return self._linearize(q, reference, weights, np.diag(weights), error, local)

    def solve(self, target: Pose, command, anchor, *, h: float) -> IKResult:
        lower, upper = self.bounds(command, h=h)
        pin = self.fk.pin
        goal = pin.SE3(pin.Quaternion(*target.q).matrix(), target.p)
        error, local, position = self._frame_geometry(command, goal)
        sigma_min, condition_number = jacobian_singularity_metrics(
            TASK_SCALE[:, None] * local
        )
        regularization_scale = singularity_regularization_scale(
            sigma_min,
            threshold=self.singularity_sigma_threshold,
            max_scale=self.singularity_max_regularization_scale,
        )
        base_weight = np.hypot(CONTINUITY_WEIGHT, ANCHOR_WEIGHT)
        weights = (base_weight * regularization_scale) * JOINT_SCALE
        joint_jacobian = np.diag(weights)
        reference = (
            CONTINUITY_WEIGHT**2 * command + ANCHOR_WEIGHT**2 * anchor
        ) / base_weight**2
        cached_key = command.tobytes()
        cached_value = self._linearize(
            command, reference, weights, joint_jacobian, error, local
        )

        def evaluate(q):
            nonlocal cached_key, cached_value, position
            key = q.tobytes()
            if key != cached_key:
                error, local, position = self._frame_geometry(q, goal)
                cached_value = self._linearize(
                    q, reference, weights, joint_jacobian, error, local
                )
                cached_key = key
            return cached_value

        initial = cached_value[0]
        initial_cost = initial @ initial
        # Pinocchio log6 has linear then angular rows. Its angular norm is the SO(3) angle.
        initial_pose_error = float(
            np.hypot(
                np.linalg.norm(position - target.p) / 0.3, np.linalg.norm(initial[3:6])
            )
        )
        q = command
        status = None
        nfev = 0
        optimality = None
        termination = classify_termination(status)
        if h > 0:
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
            termination = classify_termination(status)
            nfev = int(result.nfev)
            if status < 0:
                raise RuntimeError(f"IK optimizer failed: {result.message}")
            optimality = float(result.optimality)
            if not isfinite(optimality):
                raise RuntimeError("IK optimizer returned non-finite optimality")
            q = result.x

        # 固定边界已包含操作限位；一次检查覆盖最终数值和全部关节约束。
        validate_arm_target(q, lower, upper)
        final = evaluate(q)[0]
        if final @ final > initial_cost + OBJECTIVE_ROUNDOFF * max(1.0, initial_cost):
            raise RuntimeError("IK objective increased")

        position_error = float(np.linalg.norm(position - target.p))
        rotation_error = float(np.linalg.norm(final[3:6]))
        final_pose_error = float(np.hypot(position_error / 0.3, rotation_error))
        diagnostics = IKDiagnostics(
            termination=termination,
            status=status,
            nfev=nfev,
            optimality=optimality,
            position_error_m=position_error,
            rotation_error_rad=rotation_error,
            initial_pose_error=initial_pose_error,
            final_pose_error=final_pose_error,
            min_singular_value=sigma_min,
            condition_number=condition_number,
            regularization_scale=regularization_scale,
        )

        # status=0 是达到 max_nfev，不是正常收敛。允许有界的部分进展，
        # 但不接受它把末端误差推向更差的方向。
        if (
            status == 0
            and final_pose_error > initial_pose_error + POSE_PROGRESS_ROUNDOFF
        ):
            return IKResult(
                qpos=None,
                reason="ik_pose_error_increased",
                diagnostics=diagnostics,
            )

        if np.any(position < self.workspace_with_tolerance[:, 0]) or np.any(
            position > self.workspace_with_tolerance[:, 1]
        ):
            return IKResult(
                qpos=None,
                reason="final_eef_workspace",
                diagnostics=diagnostics,
            )
        return IKResult(qpos=q.copy(), diagnostics=diagnostics)


def prepare_reference(
    solver: IKSolver,
    reference: IKReference | None,
    measured: np.ndarray,
    *,
    control_ns: int,
    period_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """首帧给一个名义周期；后续按成功提交后的间隔分配，至多一个周期。"""
    measured = solver.measured_reference(measured)
    if reference is None:
        command = anchor = measured
        h = period_s
    else:
        command, anchor = reference.command, reference.anchor
        h = min((control_ns - reference.submitted_ns) * 1e-9, period_s)
    return measured, command, anchor, h
