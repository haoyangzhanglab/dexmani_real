"""xArm7 Pink 微分逆运动学。返回本拍可提交的关节目标，不表示已到达请求位姿。"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from math import expm1, isfinite, sqrt
from typing import TYPE_CHECKING

import numpy as np
import pink
from pink.exceptions import NoSolutionFound, NotWithinConfigurationLimits
from pink.limits import Limit
from pink.tasks import LinearHolonomicTask
from qpsolvers import available_solvers
from qpsolvers.exceptions import QPError

from dexmani_real.devices.commands import CommandSubmission
from dexmani_real.geometry import robot_model
from dexmani_real.geometry.kinematics import ArmFK
from dexmani_real.geometry.pose import XYZW_TO_WXYZ, Pose

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig

QP_SOLVER = "daqp"
POSITION_SCALE_M = 0.25
# J1–J4 承担臂形调整，较轻的腕部阻尼允许 J5–J7 优先做精细转动。
POSTURE_COST = 0.1
WRIST_POSTURE_COST = 0.06
# 下列末端误差以位置除以 POSITION_SCALE_M 后与旋转向量合并计算。
FINE_MOTION_ERROR = 0.04
# 小于约 3 mm 或 0.69° 的误差不触发臂形回正。到 5 mm 或 1.15° 时开放全部额度。
SHAPE_RECOVERY_START = 0.012
SHAPE_RECOVERY_FULL = 0.020
SHAPE_COST = 3.0
SHAPE_RADIUS_RAD = 0.35
SHAPE_CLEARANCE_RAD = 0.2
RATE_COST = 0.15
MIN_SINGULAR_DAMPING_FRACTION = 0.25
# Pink 按局部末端误差的平方施加 LM 阻尼，抑制快速转腕时的关节突变。
LM_DAMPING = 2.0
JOINT_MARGIN_RAD = 0.001
TASK_STEP_SCALE = 1.75
MAX_TASK_STEP = 0.25
RETRY_FRACTION = 1 / 3
GOAL_TOLERANCE = 1e-6
MIN_STEP_FRACTION = 1e-3
MIN_RELATIVE_PROGRESS_PER_RAD = 0.015
JOINT_APPROACH_S = 0.2
WORKSPACE_APPROACH_S = 0.1
JOINT_NORMAL_APPROACH_S = 0.06
WORKSPACE_STEP_FRACTION = 0.95
WORKSPACE_TOLERANCE_FRACTION = 0.1
EDGE_SPEED_RAD_S = 0.2
EDGE_SLOWDOWN_M = 0.01


def ik_recording_parameters() -> dict:
    path = robot_model.XARM7_XHAND_RIGHT_URDF_PATH
    return {
        "name": "Pink",
        "pink_version": pink.__version__,
        "qpsolvers_version": version("qpsolvers"),
        "qp_solver": QP_SOLVER,
        "posture_cost": POSTURE_COST,
        "wrist_posture_cost": WRIST_POSTURE_COST,
        "redundancy": "fixed_arm_wrist_coordinate",
        "fine_motion_error": FINE_MOTION_ERROR,
        "shape_recovery_start": SHAPE_RECOVERY_START,
        "shape_recovery_full": SHAPE_RECOVERY_FULL,
        "shape_cost": SHAPE_COST,
        "shape_radius_rad": SHAPE_RADIUS_RAD,
        "shape_clearance_rad": SHAPE_CLEARANCE_RAD,
        "rate_cost": RATE_COST,
        "min_singular_damping_fraction": MIN_SINGULAR_DAMPING_FRACTION,
        "lm_damping": LM_DAMPING,
        "joint_margin_rad": JOINT_MARGIN_RAD,
        "position_scale_m": POSITION_SCALE_M,
        "task_step_scale": TASK_STEP_SCALE,
        "max_task_step": MAX_TASK_STEP,
        "retry_fraction": RETRY_FRACTION,
        "goal_tolerance": GOAL_TOLERANCE,
        "min_step_fraction": MIN_STEP_FRACTION,
        "min_relative_progress_per_rad": MIN_RELATIVE_PROGRESS_PER_RAD,
        "joint_approach_s": JOINT_APPROACH_S,
        "workspace_approach_s": WORKSPACE_APPROACH_S,
        "joint_normal_approach_s": JOINT_NORMAL_APPROACH_S,
        "workspace_step_fraction": WORKSPACE_STEP_FRACTION,
        "workspace_tolerance_fraction": WORKSPACE_TOLERANCE_FRACTION,
        "edge_speed_rad_s": EDGE_SPEED_RAD_S,
        "edge_slowdown_m": EDGE_SLOWDOWN_M,
        "urdf": path.name,
        "urdf_sha256": sha256(path.read_bytes()).hexdigest(),
        "pinocchio_version": version("pin"),
        "numpy_version": np.__version__,
        f"{QP_SOLVER}_version": version(QP_SOLVER),
    }


def _approach_bounds(
    position: np.ndarray, limits: np.ndarray, dt_s: float, approach_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """接近边界时按剩余距离减速。已在缓冲区内时允许保持或退回。"""
    fraction = dt_s / (dt_s + approach_s)
    lo, hi = limits.T
    return position + fraction * np.minimum(lo - position, 0), position + fraction * np.maximum(hi - position, 0)


def _limit_norm(vector: np.ndarray, radius: float) -> np.ndarray:
    length = sqrt(vector @ vector)
    return vector if length <= radius else vector * (radius / length)


def _tracking_scale(delta: np.ndarray, error: np.ndarray, limit: float) -> float:
    """按各轴运动方向计算剩余跟踪额度，七轴共用一个比例。"""
    room = np.maximum(0, limit - np.sign(delta) * error)
    travel = np.abs(delta)
    outside = travel > room
    if not outside.any():
        return 1.0
    return float(np.min(room[outside] / travel[outside]))


@dataclass(frozen=True)
class _StepLimit(Limit):
    """Pink 的约束变量是增量 Δq。前七行约束关节，后三行约束基座系末端平移。"""

    jacobian: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    xyz_lower: np.ndarray
    xyz_upper: np.ndarray

    def compute_qp_inequalities(self, configuration, dt):
        # 增量边界已包含实际 dt、URDF 和操作限速，第二次求解只能用本拍剩余额度。
        matrix = np.concatenate((configuration.tangent.eye, self.jacobian[:3]))
        bounds = np.concatenate((self.upper, self.xyz_upper, -self.lower, -self.xyz_lower))
        return np.concatenate((matrix, -matrix)), bounds


@dataclass(slots=True)
class _Candidate:
    """关节目标的真实 FK 和相对原始请求的误差。"""

    q: np.ndarray
    transform: np.ndarray
    dp: np.ndarray
    dr: np.ndarray
    error: float

    def improves(self, previous: _Candidate, xyz_min: np.ndarray, xyz_max: np.ndarray) -> bool:
        # 只看真实 FK 降幅与七轴总位移。贴近限位时，必要的调整可能几乎沿自运动方向。
        delta = self.q - previous.q
        minimum = MIN_RELATIVE_PROGRESS_PER_RAD * previous.error * sqrt(delta @ delta)
        progress = previous.error - self.error
        xyz = self.transform[:3, 3]
        return progress > max(1e-10, minimum) and bool(((xyz >= xyz_min) & (xyz <= xyz_max)).all())


class IKReferenceError(RuntimeError):
    """参考无法支持本段继续运动；调用方须终段。"""


@dataclass(kw_only=True)
class IKResult:
    qpos: np.ndarray | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class IKReference:
    """已提交目标及其变化率（rad/s）。由调用方持有，和实测关节速度分开。"""

    command: np.ndarray
    anchor: np.ndarray
    submitted_ns: int
    target_rate: np.ndarray | None = None

    @classmethod
    def from_submission(
        cls, submission: CommandSubmission, anchor: np.ndarray, previous: IKReference | None, *, period_s: float
    ) -> IKReference:
        """首拍按名义周期从实测锚点起算，之后只用相邻两次臂邮箱发布计算目标速度。"""
        command, published = submission.command.arm_qpos, submission.arm_published_ns
        if submission.stage != "complete" or command is None or published is None:
            raise IKReferenceError("IK reference requires a fully submitted arm target")
        if previous is None:
            start, elapsed = anchor, period_s
        else:
            anchor = previous.anchor
            start, elapsed = previous.command, (published - previous.submitted_ns) * 1e-9
        if not isfinite(elapsed) or elapsed <= 0:
            raise IKReferenceError("IK arm publication interval must be positive")
        return cls(command, anchor, published, (command - start) / elapsed)


@dataclass(frozen=True, slots=True)
class IKStep:
    """本拍参考和时间预算。跟踪误差为上次提交的关节目标减实测值。"""

    command: np.ndarray
    anchor: np.ndarray
    dt_s: float
    tracking_error: np.ndarray | None = None
    previous_rate: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class _ArmShape:
    """段首构型确定的固定坐标。偏差每拍从已提交目标重算，不沿局部零空间积分。"""

    anchor: np.ndarray
    axis: np.ndarray
    confidence: float

    def task(self, command: np.ndarray, task_error: float, requested: float, weight: float) -> LinearHolonomicTask:
        # 限制本拍净回正量。静止噪声下只抑制新的偏移，不追赶已有偏差。
        ramp = (task_error - SHAPE_RECOVERY_START) / (SHAPE_RECOVERY_FULL - SHAPE_RECOVERY_START)
        correction = float(self.axis @ (self.anchor - command))
        pull = min(requested, max(-requested, correction)) * min(1.0, max(0.0, ramp)) ** 2
        return LinearHolonomicTask(
            A=self.axis[None], b=np.array([pull]), q_0=command, cost=float(SHAPE_COST * self.confidence * weight)
        )


class IKSolver:
    def __init__(self, config: RealConfig):
        if QP_SOLVER not in available_solvers:
            raise RuntimeError(f"Pink IK needs {QP_SOLVER}. Install dexmani_real[control].")
        arm, motion, environment = config.arm, config.motion, config.environment
        motion.validate()
        self.gamma = motion.ik_singularity_threshold
        self.max_step = np.deg2rad(motion.ik_max_joint_step_deg)
        self.max_tracking_error = np.deg2rad(motion.ik_max_tracking_error_deg)
        self.limits = np.column_stack((arm.joint_limit_lower, arm.joint_limit_upper))
        # 给伺服插值留余量。已在边缘的关节仍可保持或向内运动。
        margin = np.minimum(JOINT_MARGIN_RAD, 0.25 * (self.limits[:, 1] - self.limits[:, 0]))
        self.approach_limits = self.limits + np.column_stack((margin, -margin))
        self.workspace = environment.workspace.as_array()
        tolerance = environment.eef_workspace_tolerance_m
        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("eef_workspace_tolerance_m must be finite and non-negative")
        margin = np.array([-tolerance, tolerance])
        self.workspace_with_tolerance = self.workspace + margin
        self.approach_workspace = self.workspace + WORKSPACE_TOLERANCE_FRACTION * margin
        inset = motion.ik_workspace_margin_m
        self.inner_workspace = self.workspace + np.array([inset, -inset])
        if (self.inner_workspace[:, 0] >= self.inner_workspace[:, 1]).any():
            raise ValueError("ik_workspace_margin_m leaves no interior workspace")
        self.fk = ArmFK()
        model = self.fk.model
        lower, upper = model.lowerPositionLimit, model.upperPositionLimit
        if not np.isfinite((lower, upper)).all() or (lower >= upper).any():
            raise ValueError("arm model requires finite ordered joint limits")
        if ((self.limits[:, 0] < lower - 1e-5) | (self.limits[:, 1] > upper + 1e-5)).any():
            raise ValueError("operational limits exceed model limits")
        self.speed = min(
            np.deg2rad(motion.ik_target_speed_deg_s), arm.max_joint_velocity_rad_per_s, float(model.velocityLimit.min())
        )
        self.max_rate_change = motion.ik_max_rate_change_ratio * self.speed
        self.configuration = pink.Configuration(model, self.fk.data, np.asarray(arm.home_qpos, dtype=np.float64))
        frame = model.frames[self.fk.eef_frame_id].name
        self.frame_task = pink.FrameTask(
            frame, position_cost=1 / POSITION_SCALE_M, orientation_cost=1.0, lm_damping=LM_DAMPING
        )
        self.posture_task = pink.PostureTask(cost=POSTURE_COST)
        self.posture_cost_sq = np.square([POSTURE_COST] * 4 + [WRIST_POSTURE_COST] * 3)
        self._shape: _ArmShape | None = None

    def prepare_step(
        self, previous: IKReference | None, measured: np.ndarray, *, control_ns: int, period_s: float
    ) -> IKStep:
        """首拍在实测位置锚定。后续从上次提交计时，速度预算最多一个周期。"""
        if not isfinite(period_s) or period_s <= 0:
            raise IKReferenceError("IK control period must be finite and positive")
        try:
            measured = robot_model.arm_reference_from_feedback(measured, *self.limits.T)
        except ValueError as exc:
            raise IKReferenceError(f"invalid arm feedback: {exc}") from exc
        if previous is None:
            q = anchor = measured
            dt = period_s
            previous_rate = None
        else:
            q, anchor = previous.command, previous.anchor
            dt = min((control_ns - previous.submitted_ns) * 1e-9, period_s)
            previous_rate = previous.target_rate
            if previous_rate is not None and not (np.abs(previous_rate) <= self.max_rate_change).all():
                raise IKReferenceError("previous IK target rate does not permit a hold")

        # 参考已经失配时不能沿用旧目标，也不能从实测位置另起一步造成跳变。
        error = q - measured
        gap = np.abs(error)
        worst = gap.max()
        limit = self.max_tracking_error
        if worst > limit + 1e-9:
            raise IKReferenceError(
                f"J{gap.argmax() + 1} target differs from feedback by {np.rad2deg(worst):.2f} deg "
                f"(limit {np.rad2deg(limit):.2f} deg)"
            )
        return IKStep(q, anchor, dt, error, previous_rate)

    def eef_pose(self, qpos: np.ndarray) -> Pose:
        """基座系中的 URDF 末端位姿。"""
        transform = self.fk.forward(qpos)
        quat = self.fk.pin.Quaternion(transform[:3, :3]).coeffs()
        return Pose(transform[:3, 3], quat[XYZW_TO_WXYZ])

    def _bounds(self, step: IKStep, xyz: np.ndarray, jacobian: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        q, dt = step.command, step.dt_s
        lo, hi = self.workspace.T
        left, right = np.maximum(xyz - lo, 0), np.maximum(hi - xyz, 0)
        # 靠近任一面时整体减速，限制短力臂处的转角和线性化误差。
        distance = min(left.min(), right.min())
        ramp = min(1.0, distance / EDGE_SLOWDOWN_M)
        speed = self.speed - (1 - ramp) * max(0.0, self.speed - EDGE_SPEED_RAD_S)
        delta = min(self.max_step, speed * dt)

        # Ruckig 各轴独立制动。限制单个关节朝各面的位移贡献，不能依赖其他轴同步抵消。
        linear = jacobian[:3]
        lever = np.abs(linear)
        # 按剩余行程指数减速。一拍最多前进一个时间常数，低频时仍保留制动余量。
        fraction = -expm1(-min(1.0, dt / JOINT_NORMAL_APPROACH_S))

        def travel(sign: int) -> np.ndarray:
            room = np.where(sign * linear > 0, right[:, None], left[:, None])
            angles = np.divide(room, lever, out=np.full_like(lever, np.inf), where=lever != 0)
            available = angles.min(axis=0)
            if step.tracking_error is not None:
                # 同向尚未跟上的位移也占用制动空间，反向退回不扣减。
                available -= np.maximum(0, sign * step.tracking_error)
            return np.clip(fraction * available, 0, delta)

        lo, hi = _approach_bounds(q, self.approach_limits, dt, JOINT_APPROACH_S)
        lower = np.maximum(self.limits[:, 0], np.maximum(q - travel(-1), lo))
        upper = np.minimum(self.limits[:, 1], np.minimum(q + travel(1), hi))
        if step.previous_rate is not None:
            # 两次 QP 都约束相对上一提交的净位移。缩步和延迟发布只会把速度拉向零。
            lower = np.maximum(lower, q + dt * (step.previous_rate - self.max_rate_change))
            upper = np.minimum(upper, q + dt * (step.previous_rate + self.max_rate_change))
        if (lower > upper).any():
            raise IKReferenceError("IK feasible range unavailable")
        return lower, upper, delta

    def _linearize(self, q: np.ndarray) -> np.ndarray:
        """以本拍参考或已验收候选更新 Pink，返回基座系几何雅可比。"""
        configuration, pin = self.configuration, self.fk.pin
        configuration.update(q)
        return pin.getFrameJacobian(
            configuration.model, configuration.data, self.fk.eef_frame_id, pin.LOCAL_WORLD_ALIGNED
        )

    def _nullspace(self, jacobian: np.ndarray) -> tuple[np.ndarray, float, float]:
        """七轴对六维末端任务的自运动方向、可信度及近奇异附加阻尼。"""
        scaled = jacobian.copy()
        scaled[:3] /= POSITION_SCALE_M
        _, sigma, vt = np.linalg.svd(scaled)
        threshold = self.gamma * sigma[0]
        return vt[-1], min(1.0, sigma[-1] / threshold), max(0.0, threshold**2 - sigma[-1] ** 2)

    def _arm_shape(self, anchor: np.ndarray) -> _ArmShape:
        # 策略和接管可共用求解器。只复用相同锚点的几何量，不缓存控制历史。
        if self._shape is not None and np.array_equal(self._shape.anchor, anchor):
            return self._shape
        fk = self.fk
        jacobian = fk.pin.computeFrameJacobian(fk.model, fk.data, anchor, fk.eef_frame_id, fk.pin.LOCAL_WORLD_ALIGNED)
        n, confidence, _ = self._nullspace(jacobian)
        # 按段首自运动在肩肘、腕部的占比分组加权。腕部主导时仍能观测其偏移。
        axis = self.posture_cost_sq * n
        axis[:4] *= n[:4] @ n[:4]
        axis[4:] *= n[4:] @ n[4:]
        axis /= np.linalg.norm(axis)
        # SVD 方向翻号时，坐标与误差同时翻号，二次代价不变。
        self._shape = _ArmShape(anchor.copy(), axis, confidence)
        return self._shape

    def _shape_weight(self, step: IKStep, q: np.ndarray, n: np.ndarray) -> float:
        # 段首坐标只在局部有效。某轴接近限位时，按沿 n 正反两向可用的较短行程让步。
        offset = step.anchor - q
        locality = 1 / (1 + (offset @ offset) / SHAPE_RADIUS_RAD**2)
        lo, hi = self.approach_limits.T
        clearance = np.minimum(q - lo, hi - q) / np.maximum(np.abs(n), 1e-6)
        return float(locality * np.clip(clearance.min() / SHAPE_CLEARANCE_RAD, 0, 1))

    def _posture_task(
        self, step: IKStep, q: np.ndarray, null_axis: np.ndarray, damping: float, rate_weight: float
    ) -> pink.PostureTask:
        """把关节阻尼和上拍速度先验合并到同一个对角二次代价。"""
        weight = self.posture_cost_sq + damping
        target = q
        if step.previous_rate is not None and rate_weight > 0:
            # 削弱自运动惯性。两次求解都从本拍起点外推，临近停稳时撤去先验。
            rate = step.previous_rate
            prior = step.command + step.dt_s * (rate - (rate @ null_axis) * null_axis)
            cost = min(1.0, np.max(np.abs(rate)) / self.speed) * (RATE_COST * rate_weight) ** 2
            weight = weight + cost
            target = q + (cost / weight) * (prior - q)
        self.posture_task.cost = np.sqrt(weight)
        self.posture_task.set_target(target)
        return self.posture_task

    def _pink_step(
        self, step: IKStep, current: _Candidate, limit: _StepLimit, task_limit: float, *, retry: bool
    ) -> np.ndarray | None:
        """首次没有进展时，第二次沿原始误差等比缩步，只保留阻尼与硬约束。"""
        pin, dt = self.fk.pin, step.dt_s
        requested = min(current.error, task_limit)
        if retry:
            requested *= RETRY_FRACTION
            ratio = requested / current.error
            dp, dr = ratio * current.dp, ratio * current.dr
        else:
            dp = _limit_norm(current.dp, POSITION_SCALE_M * task_limit)
            dr = _limit_norm(current.dr, task_limit)
        pose = current.transform
        self.frame_task.set_target(pin.SE3(pin.exp3(dr) @ pose[:3, :3], pose[:3, 3] + dp))

        n, confidence, damping = self._nullspace(limit.jacobian)
        activity = min(1.0, current.error / FINE_MOTION_ERROR)
        damping *= max(MIN_SINGULAR_DAMPING_FRACTION, activity)
        # 精调和远距离追赶时都降低次任务权重，让末端优先。
        relative_step = 0.0 if retry else requested / max(FINE_MOTION_ERROR, current.error)
        posture = self._posture_task(step, current.q, activity * confidence * n, damping, relative_step)
        tasks: list[pink.Task] = [self.frame_task, posture]
        if not retry:
            # 只在段首坐标仍能分辨当前自运动时施加引导。奇异点处主动放松。
            shape = self._arm_shape(step.anchor)
            alignment = shape.axis @ n
            weight = relative_step * (confidence * alignment) ** 2 * self._shape_weight(step, current.q, n)
            tasks.append(shape.task(step.command, current.error, requested, weight))
        try:
            velocity = pink.solve_ik(self.configuration, tasks, dt, solver=QP_SOLVER, limits=[limit], primal_tol=1e-10)
        except (NoSolutionFound, NotWithinConfigurationLimits, QPError) as exc:
            raise IKReferenceError(f"Pink IK failed: {exc}") from exc

        # 七轴均为标量 revolute。按原始关节坐标积分，不做 ±π 折返。
        delta = velocity * dt
        lo, hi = limit.lower, limit.upper
        if delta.shape != lo.shape or not np.isfinite(delta).all() or ((delta < lo - 1e-9) | (delta > hi + 1e-9)).any():
            raise IKReferenceError("Pink IK returned an invalid joint step")
        # 远目标不接受几乎静止的解，精调时随残差减小门槛。
        if np.max(np.abs(delta)) < MIN_STEP_FRACTION * requested * activity:
            return None
        return delta

    def _result(self, candidate: _Candidate, lower: np.ndarray, upper: np.ndarray) -> IKResult:
        try:
            robot_model.validate_arm_target(candidate.q, lower, upper)
        except robot_model.PositionLimitError as exc:
            raise IKReferenceError("IK target outside feasible range") from exc
        lo, hi = self.workspace_with_tolerance.T
        xyz = candidate.transform[:3, 3]
        if ((xyz < lo) | (xyz > hi)).any():
            return IKResult(qpos=None, reason="final_eef_workspace")
        return IKResult(qpos=candidate.q.copy())

    def solve(self, target: Pose, step: IKStep) -> IKResult:
        dt, pin = step.dt_s, self.fk.pin
        if not isfinite(dt) or dt < 0:
            raise IKReferenceError("IK time step must be finite and non-negative")
        rotation = pin.Quaternion(*target.q).matrix()

        def evaluate(q: np.ndarray) -> _Candidate:
            pose = self.fk.forward(q)
            dp = target.p - pose[:3, 3]
            dr = pin.log3(rotation @ pose[:3, :3].T)
            error = sqrt(dp @ dp / POSITION_SCALE_M**2 + dr @ dr)
            if not isfinite(error):
                raise ValueError("non-finite IK error")
            return _Candidate(q, pose, dp, dr, error)

        first = current = evaluate(step.command)
        if dt == 0 or first.error < GOAL_TOLERANCE:
            return self._result(first, *self.limits.T)

        start = first.transform[:3, 3]
        jacobian = self._linearize(first.q)
        lower, upper, budget = self._bounds(step, start, jacobian)
        task_limit = min(MAX_TASK_STEP, TASK_STEP_SCALE * budget)
        # FK 按名义边界验收，已越界的轴只能保持或退回。线性化留出余量，但不挡住贴边目标。
        lo, hi = _approach_bounds(start, self.approach_workspace, dt, WORKSPACE_APPROACH_S)
        xyz_min = np.maximum(lo, np.minimum(start, self.workspace[:, 0]))
        xyz_max = np.minimum(hi, np.maximum(start, self.workspace[:, 1]))
        goal_min = np.maximum(xyz_min, np.minimum(target.p, self.inner_workspace[:, 0]))
        goal_max = np.minimum(xyz_max, np.maximum(target.p, self.inner_workspace[:, 1]))

        for iteration in range(2):
            if current is not first:
                jacobian = self._linearize(current.q)
            xyz = current.transform[:3, 3]
            limit = _StepLimit(
                jacobian,
                lower - current.q,
                upper - current.q,
                WORKSPACE_STEP_FRACTION * np.minimum(goal_min - xyz, 0),
                WORKSPACE_STEP_FRACTION * np.maximum(goal_max - xyz, 0),
            )
            retry = iteration == 1 and current is first
            delta = self._pink_step(step, current, limit, task_limit, retry=retry)
            if delta is None:
                continue
            for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                trial = evaluate(np.clip(current.q + scale * delta, lower, upper))
                if trial.improves(current, xyz_min, xyz_max):
                    current = trial
                    break
            if current.error < GOAL_TOLERANCE:
                break

        if current is first:
            return IKResult(qpos=None, reason="ik_no_progress")
        # 反馈滞后时等比缩放七轴，避免其他关节补偿绕行。缩步后仍须通过真实 FK 验收。
        if step.tracking_error is not None:
            delta = current.q - first.q
            scale = _tracking_scale(delta, step.tracking_error, self.max_tracking_error)
            if scale < 1.0:
                current = evaluate(first.q + scale * delta)
                if not current.improves(first, xyz_min, xyz_max):
                    return IKResult(qpos=None, reason="ik_tracking_limit")
        return self._result(current, lower, upper)
