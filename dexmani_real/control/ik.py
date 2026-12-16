"""xArm7 有界 J-PARSE 跟随。返回本拍可提交的关节目标，不表示已到达请求位姿。"""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from math import isfinite
from typing import TYPE_CHECKING, cast

import daqp
import numpy as np

from dexmani_real.devices.commands import CommandSubmission
from dexmani_real.geometry import robot_model
from dexmani_real.geometry.kinematics import ArmFK
from dexmani_real.geometry.pose import XYZW_TO_WXYZ, Pose

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig

POSITION_SCALE_M = 0.28
# 预测无法跟上时，用本拍角度预算缩小请求。
TASK_STEP_SCALE = 1.5
MAX_TASK_STEP = 0.25
JOINT_APPROACH_S = 0.2
WORKSPACE_APPROACH_S = 0.1
WORKSPACE_RELEASE_S = 0.025
WORKSPACE_STEP_FRACTION = 0.95
WORKSPACE_TOLERANCE_FRACTION = 0.1
EDGE_JOINT_CONTRIBUTION_M_S = 0.08
MIN_LEVER_ARM_M = 0.4
MAX_ANCHOR_GAIN = 0.05
# 肩部三轴保留较弱的回正偏好，允许随腕部转向，同时约束长时间重复动作中的漂移。
ANCHOR_WEIGHTS = np.array([0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0])


def ik_recording_parameters() -> dict:
    import pinocchio as pin

    path = robot_model.XARM7_XHAND_RIGHT_URDF_PATH
    return {
        "name": "bounded J-PARSE",
        "position_scale_m": POSITION_SCALE_M,
        "task_step_scale": TASK_STEP_SCALE,
        "max_task_step": MAX_TASK_STEP,
        "joint_approach_s": JOINT_APPROACH_S,
        "workspace_approach_s": WORKSPACE_APPROACH_S,
        "workspace_release_s": WORKSPACE_RELEASE_S,
        "workspace_step_fraction": WORKSPACE_STEP_FRACTION,
        "workspace_tolerance_fraction": WORKSPACE_TOLERANCE_FRACTION,
        "edge_joint_contribution_m_s": EDGE_JOINT_CONTRIBUTION_M_S,
        "min_lever_arm_m": MIN_LEVER_ARM_M,
        "max_anchor_gain": MAX_ANCHOR_GAIN,
        "anchor_weights": ANCHOR_WEIGHTS.tolist(),
        "urdf": path.name,
        "urdf_sha256": sha256(path.read_bytes()).hexdigest(),
        "pinocchio_version": pin.__version__,
        "numpy_version": np.__version__,
        "daqp_version": version("daqp"),
    }


def _approach_bounds(
    position: np.ndarray, limits: np.ndarray, dt_s: float, approach_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """接近边界时按剩余距离减速。已在缓冲区内时允许保持或退回。"""
    fraction = dt_s / (dt_s + approach_s)
    lo, hi = limits.T
    return position + fraction * np.minimum(lo - position, 0), position + fraction * np.maximum(hi - position, 0)


def _joint_step(
    jacobian: np.ndarray,
    error: np.ndarray,
    toward_anchor: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    gamma: float,
    task_limit: float,
) -> np.ndarray:
    """有界加权最小二乘。无约束、无回正偏好时的逆增益为 σ / max(σ, γσ₁)²。"""
    # JᵀJ 的七个特征值就是 σ²（含冗余方向的零）。只给弱方向补足曲率。
    hessian = jacobian.T @ jacobian
    values, axes = np.linalg.eigh(hessian)
    weights = np.maximum(gamma**2 * values[-1] - values, 0.0)
    regularizer = (axes * weights) @ axes.T
    hessian += regularizer
    bias = regularizer @ (ANCHOR_WEIGHTS * toward_anchor)

    # DAQP 前七项直接约束关节增量，后三项约束同尺度下的末端平移 J_xyz @ delta。
    translation = jacobian[:3]

    def bounded_step(twist: np.ndarray) -> tuple[np.ndarray, float]:
        length = float(np.linalg.norm(twist))
        gain = min(MAX_ANCHOR_GAIN, 0.5 * length)
        rhs = jacobian.T @ twist + gain * bias
        delta, _, status, _ = daqp.solve(hessian, -rhs, translation, upper, lower, primal_tol=1e-10)
        if status != 1:
            raise RuntimeError(f"IK quadratic program failed (DAQP status {status})")
        return delta, length

    delta, length = bounded_step(error)
    if length <= task_limit:
        return delta
    # 能跟上的大步保留完整位移。按预测残差平滑过渡到局部目标，快速转腕时单独限旋转。
    weight = min(1.0, np.linalg.norm(error - jacobian @ delta) / task_limit)
    local = error * (task_limit / max(task_limit, float(np.linalg.norm(error[:3]))))
    local[3:] *= task_limit / max(task_limit, float(np.linalg.norm(local[3:])))
    adjusted = error + weight * (local - error)
    if not np.array_equal(adjusted, error):
        delta, _ = bounded_step(adjusted)
    return delta


class IKReferenceError(RuntimeError):
    """参考无法支持本段继续运动；调用方须终段。"""


@dataclass(kw_only=True)
class IKResult:
    qpos: np.ndarray | None
    reason: str | None = None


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

    command: np.ndarray
    anchor: np.ndarray
    dt_s: float


class IKSolver:
    def __init__(self, config: "RealConfig"):
        arm, environment = config.arm, config.environment
        target_speed = np.deg2rad(config.motion.ik_target_speed_deg_s)
        device_speed = arm.max_joint_velocity_rad_per_s
        if not isfinite(target_speed) or target_speed <= 0:
            raise ValueError("ik_target_speed_deg_s must be finite and positive")
        self.gamma = config.motion.ik_singularity_threshold
        if not 0 < self.gamma < 1:
            raise ValueError("ik_singularity_threshold must be in (0, 1)")
        self.speed = min(target_speed, device_speed)
        self.limits = np.column_stack((arm.joint_limit_lower, arm.joint_limit_upper))
        self.workspace = environment.workspace.as_array()
        tolerance = environment.eef_workspace_tolerance_m
        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("eef_workspace_tolerance_m must be finite and non-negative")
        margin = np.array([-tolerance, tolerance])
        self.workspace_with_tolerance = self.workspace + margin
        # IK 只使用少量工作空间容差，剩余部分留给伺服插值。
        self.approach_workspace = self.workspace + WORKSPACE_TOLERANCE_FRACTION * margin
        self.fk = ArmFK()
        model = self.fk.model
        lower, upper = model.lowerPositionLimit, model.upperPositionLimit
        if not np.isfinite((lower, upper)).all() or (lower >= upper).any():
            raise ValueError("arm model requires finite ordered joint limits")
        if ((self.limits[:, 0] < lower - 1e-5) | (self.limits[:, 1] > upper + 1e-5)).any():
            raise ValueError("operational limits exceed model limits")

    def prepare_step(
        self, previous: IKReference | None, measured: np.ndarray, *, control_ns: int, period_s: float
    ) -> IKStep:
        """首拍在实测位置锚定。后续从上次提交计时，速度预算最多一个周期。"""
        try:
            measured = robot_model.arm_reference_from_feedback(measured, *self.limits.T)
        except robot_model.PositionLimitError as exc:
            raise IKReferenceError("measured arm outside operational limits") from exc
        if previous is None:
            return IKStep(measured, measured, period_s)
        elapsed_s = (control_ns - previous.submitted_ns) * 1e-9
        return IKStep(previous.command, previous.anchor, min(elapsed_s, period_s))

    def eef_pose(self, qpos: np.ndarray) -> Pose:
        """基座系中的 URDF 末端位姿。"""
        transform = self.fk.forward(qpos)
        quat = self.fk.pin.Quaternion(transform[:3, :3]).coeffs()
        return Pose(transform[:3, 3], quat[XYZW_TO_WXYZ])

    def _bounds(
        self, step: IKStep, xyz: np.ndarray, goal: np.ndarray, jacobian: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        # 沿边界转腕时，关节对法向速度的贡献在 IK 终点抵消，伺服插值中未必同步抵消。
        # 朝边界运动时提前减速。当前位置与目标都有余量时，较快恢复速度。
        lower_xyz, upper_xyz = self.workspace.T

        def clearance(p):
            return np.maximum(0.0, np.minimum(p - lower_xyz, upper_xyz - p))

        distance = clearance(xyz)
        shared = np.minimum(distance, clearance(goal))
        allowance = EDGE_JOINT_CONTRIBUTION_M_S + distance / WORKSPACE_APPROACH_S + shared / WORKSPACE_RELEASE_S
        # 短力臂处也要限制转角，避免一阶近似失效。贴边时单轴最多 0.2 rad/s。
        lever = np.maximum(MIN_LEVER_ARM_M, np.abs(jacobian[:3]).max(axis=1))
        delta = min(self.speed * step.dt_s, (step.dt_s * allowance / lever).min())
        q = step.command
        lo, hi = _approach_bounds(q, self.limits, step.dt_s, JOINT_APPROACH_S)
        lower = np.maximum(self.limits[:, 0], np.maximum(q - delta, lo))
        upper = np.minimum(self.limits[:, 1], np.minimum(q + delta, hi))
        if (lower >= upper).any():
            raise IKReferenceError("IK feasible range unavailable")
        return lower, upper, delta

    def solve(self, target: Pose, step: IKStep) -> IKResult:
        if not isfinite(step.dt_s) or step.dt_s < 0:
            raise IKReferenceError("IK time step must be finite and non-negative")
        pin, model, data = self.fk.pin, self.fk.model, self.fk.data
        frame = self.fk.eef_frame_id
        rotation = pin.Quaternion(*target.q).matrix()

        def evaluate(q):
            current = self.fk.forward(q)
            xyz = current[:3, 3]
            error = np.concatenate(((target.p - xyz) / POSITION_SCALE_M, pin.log3(rotation @ current[:3, :3].T)))
            cost = error @ error
            if not isfinite(cost):
                raise ValueError("non-finite IK error")
            return error, cost, xyz

        q = step.command
        error, cost, xyz = evaluate(q)
        lower, upper = self.limits.T
        initial_cost = cost
        for iteration in range(2):
            if step.dt_s == 0 or cost < 1e-12:
                break
            jacobian = pin.computeFrameJacobian(model, data, q, frame, pin.LOCAL_WORLD_ALIGNED)
            # 两次线性化都相对本拍起点计预算，第二次只使用剩余范围。
            if iteration == 0:
                lower, upper, budget = self._bounds(step, xyz, target.p, jacobian)
                task_limit = min(MAX_TASK_STEP, TASK_STEP_SCALE * budget)
                xyz_min, xyz_max = _approach_bounds(xyz, self.approach_workspace, step.dt_s, WORKSPACE_APPROACH_S)
                # 线性预测止于名义边界，少量容差仅供实际 FK 使用。
                goal_min = np.maximum(xyz_min, self.workspace[:, 0])
                goal_max = np.minimum(xyz_max, self.workspace[:, 1])
                xyz_scale = WORKSPACE_STEP_FRACTION / POSITION_SCALE_M
            lo = np.concatenate((lower - q, xyz_scale * np.minimum(goal_min - xyz, 0)))
            hi = np.concatenate((upper - q, xyz_scale * np.maximum(goal_max - xyz, 0)))
            if iteration and cost == initial_cost:
                # 分量裁剪或姿态偏好可能改变下降方向。沿原始误差等比缩步，撤掉偏好。
                twist = error * min(1.0, task_limit / np.sqrt(cost))
                anchor = q
            else:
                twist = error.copy()
                twist[:3] = np.clip(twist[:3], lo[-3:], hi[-3:])
                anchor = step.anchor
            # 力臂按米计算完毕，再将平移行与误差归一到相同尺度。
            jacobian[:3] *= 1 / POSITION_SCALE_M
            delta = _joint_step(jacobian, twist, anchor - q, lo, hi, self.gamma, task_limit)
            # 线性约束只在当前切空间成立，按实际 FK 与原始目标验收。
            for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                candidate = np.clip(q + scale * delta, lower, upper)
                residual, new_cost, position = evaluate(candidate)
                if new_cost < cost and ((position >= xyz_min) & (position <= xyz_max)).all():
                    q, error, cost, xyz = candidate, residual, new_cost, position
                    break
        # 零时长或目标已到达时直接保持原参考，也要遵守同一组操作限位。
        try:
            robot_model.validate_arm_target(q, lower, upper)
        except robot_model.PositionLimitError as exc:
            raise IKReferenceError("IK target outside feasible range") from exc
        lo, hi = self.workspace_with_tolerance.T
        if ((xyz < lo) | (xyz > hi)).any():
            return IKResult(qpos=None, reason="final_eef_workspace")
        if step.dt_s > 0 and cost >= 1e-12 and cost >= initial_cost:
            return IKResult(qpos=None, reason="ik_no_progress")
        return IKResult(qpos=q.copy())
