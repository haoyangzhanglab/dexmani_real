"""xArm7 Pink 微分逆运动学。返回本拍可提交的关节目标，不表示已到达请求位姿。"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import TYPE_CHECKING

import numpy as np
import pink
import pinocchio as pin
from pink.exceptions import NoSolutionFound, NotWithinConfigurationLimits
from pink.limits import Limit
from pink.tasks import LinearHolonomicTask
from qpsolvers import available_solvers
from qpsolvers.exceptions import QPError

from dexmani_real.geometry.pose import XYZW_TO_WXYZ, Pose
from dexmani_real.kinematics import IKReferenceError, robot_model
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.kinematics.ik_limits import IKLimits, tracking_scale

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig
    from dexmani_real.robots.commands import CommandSubmission


def _limit_norm(vector: np.ndarray, radius: float) -> np.ndarray:
    length = sqrt(vector @ vector)
    return vector if length <= radius else vector * (radius / length)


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

    def improves(self, previous: _Candidate, xyz_min: np.ndarray, xyz_max: np.ndarray, min_progress: float) -> bool:
        # 只看真实 FK 降幅与七轴总位移。贴近限位时，必要的调整可能几乎沿自运动方向。
        delta = self.q - previous.q
        minimum = min_progress * previous.error * sqrt(delta @ delta)
        progress = previous.error - self.error
        xyz = self.transform[:3, 3]
        return progress > max(1e-10, minimum) and bool(((xyz >= xyz_min) & (xyz <= xyz_max)).all())


@dataclass(kw_only=True)
class IKResult:
    qpos: np.ndarray | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class IKReference:
    """已提交目标及其变化率（rad/s）。由调用方持有，和实测关节速度分开。"""

    command: np.ndarray
    shape: _ArmShape
    submitted_ns: int
    target_rate: np.ndarray


@dataclass(frozen=True, slots=True)
class IKStep:
    """本拍从上次提交位置出发。首拍从实测位置起算，时间预算为名义周期。"""

    command: np.ndarray
    shape: _ArmShape
    dt_s: float
    tracking_error: np.ndarray
    previous: IKReference | None
    transform: np.ndarray

    @property
    def eef_pose(self) -> Pose:
        """腕姿映射、点动和求解共享本拍起点的 FK。"""
        quat = pin.Quaternion(self.transform[:3, :3]).coeffs()
        return Pose(self.transform[:3, 3], quat[XYZW_TO_WXYZ])

    def commit(self, submission: CommandSubmission) -> IKReference:
        """后续目标速度取相邻两次臂邮箱发布的时间差，不使用求解预算。"""
        command, published = submission.command.arm_qpos, submission.arm_published_ns
        if submission.stage != "complete" or command is None or published is None or published <= 0:
            raise IKReferenceError("IK reference requires a fully submitted arm target")
        elapsed = self.dt_s if self.previous is None else (published - self.previous.submitted_ns) * 1e-9
        if elapsed <= 0:
            raise IKReferenceError("IK arm publication interval must be positive")
        return IKReference(command, self.shape, published, (command - self.command) / elapsed)


@dataclass(frozen=True, slots=True)
class _ArmShape:
    """段首构型确定的固定坐标。偏差每拍从已提交目标重算，不沿局部零空间积分。"""

    anchor: np.ndarray
    axis: np.ndarray
    confidence: float


class DifferentialIK:
    """从实测或最近一次完整提交出发，求一拍受约束的 xArm7 目标。"""

    def __init__(self, config: RealConfig):
        self.ik = config.ik
        if self.ik.qp_solver not in available_solvers:
            raise RuntimeError(f"Pink IK needs {self.ik.qp_solver}. Install dexmani_real[control].")
        self.singularity_threshold = config.motion.ik_singularity_threshold
        self.fk = XArm7Kinematics()
        model = self.fk.model
        self.limits = IKLimits(config, model)
        self.configuration = pink.Configuration(model, self.fk.data, np.asarray(config.arm.home_qpos, dtype=np.float64))
        frame = model.frames[self.fk.eef_frame_id].name
        self.frame_task = pink.FrameTask(
            frame, position_cost=1 / self.ik.position_scale_m, orientation_cost=1.0, lm_damping=self.ik.lm_damping
        )
        self.posture_task = pink.PostureTask(cost=self.ik.posture_cost)
        self.posture_cost_sq = np.square([self.ik.posture_cost] * 4 + [self.ik.wrist_posture_cost] * 3)

    def prepare_step(
        self, previous: IKReference | None, measured: np.ndarray, *, control_ns: int, period_s: float
    ) -> IKStep:
        """首拍在实测位置锚定。后续从上次提交计时，速度预算最多一个周期。"""
        if not isfinite(period_s) or period_s <= 0:
            raise IKReferenceError("IK control period must be finite and positive")
        try:
            measured = robot_model.arm_reference_from_feedback(measured, *self.limits.joints.T)
        except ValueError as exc:
            raise IKReferenceError(f"invalid arm feedback: {exc}") from exc
        if previous is None:
            return IKStep(
                measured, self._arm_shape(measured), period_s, np.zeros_like(measured), None, self.fk.forward(measured)
            )

        elapsed = (control_ns - previous.submitted_ns) * 1e-9
        if elapsed < 0:
            raise IKReferenceError("IK control time predates the previous submission")
        if not (np.abs(previous.target_rate) <= self.limits.max_rate_change).all():
            raise IKReferenceError("previous IK target rate does not permit a hold")
        # 跟踪失配时不能从实测位置另起一步造成跳变。
        error = previous.command - measured
        gap = np.abs(error)
        worst = gap.max()
        if worst > self.limits.max_tracking_error + 1e-9:
            raise IKReferenceError(
                f"J{gap.argmax() + 1} target differs from feedback by {np.rad2deg(worst):.2f} deg "
                f"(limit {np.rad2deg(self.limits.max_tracking_error):.2f} deg)"
            )
        return IKStep(
            previous.command, previous.shape, min(elapsed, period_s), error, previous, self.fk.forward(previous.command)
        )

    def solve(self, target: Pose, step: IKStep) -> IKResult:
        """向目标做至多两次线性化，每次用真实 FK 核验进展和边界。

        两次共享单拍关节预算。首次无进展时从原点重试，有进展时只修正剩余误差。
        """
        ik = self.ik
        dt = step.dt_s
        rotation = pin.Quaternion(*target.q).matrix()

        def evaluate(q: np.ndarray, pose: np.ndarray) -> _Candidate:
            dp = target.p - pose[:3, 3]
            dr = pin.log3(rotation @ pose[:3, :3].T)
            error = sqrt(dp @ dp / ik.position_scale_m**2 + dr @ dr)
            if not isfinite(error):
                raise ValueError("non-finite IK error")
            return _Candidate(q, pose, dp, dr, error)

        first = evaluate(step.command, step.transform)
        if dt == 0 or first.error < ik.goal_tolerance:
            return self._result(first, *self.limits.joints.T)

        start = first.transform[:3, 3]
        jacobian = self._linearize(first.q)
        lower, upper, budget = self.limits.joint_bounds(step, start, jacobian)
        task_limit = min(ik.max_task_step, ik.task_step_scale * budget)
        xyz_min, xyz_max, goal_min, goal_max = self.limits.workspace_bounds(start, target.p, dt)

        current = first
        for iteration in range(2):
            if current.error < ik.goal_tolerance:
                break
            retry = iteration == 1 and current is first
            if current is not first:
                jacobian = self._linearize(current.q)
            xyz = current.transform[:3, 3]
            limit = _StepLimit(
                jacobian,
                lower - current.q,
                upper - current.q,
                ik.workspace_step_fraction * np.minimum(goal_min - xyz, 0),
                ik.workspace_step_fraction * np.maximum(goal_max - xyz, 0),
            )
            delta = self._pink_step(step, current, limit, task_limit, retry=retry)
            if delta is None:
                continue
            # 线性近似在边界处可能过冲，优先接受保持原方向的最大可行步。
            for backtrack in range(ik.backtracking_steps):
                q = np.clip(current.q + (ik.backtracking_ratio**backtrack) * delta, lower, upper)
                candidate = evaluate(q, self.fk.forward(q))
                if candidate.improves(current, xyz_min, xyz_max, ik.min_relative_progress_per_rad):
                    current = candidate
                    break
        if current is first:
            return IKResult(qpos=None, reason="ik_no_progress")

        # 反馈滞后时等比缩放七轴，避免其他关节补偿绕行。缩步后仍须通过真实 FK 验收。
        delta = current.q - first.q
        scale = tracking_scale(delta, step.tracking_error, self.limits.max_tracking_error)
        if scale < 1.0:
            q = first.q + scale * delta
            current = evaluate(q, self.fk.forward(q))
            if not current.improves(first, xyz_min, xyz_max, ik.min_relative_progress_per_rad):
                return IKResult(qpos=None, reason="ik_tracking_limit")
        return self._result(current, lower, upper)

    def _linearize(self, q: np.ndarray) -> np.ndarray:
        """以本拍参考或已验收候选更新 Pink，返回基座系几何雅可比。"""
        configuration = self.configuration
        configuration.update(q)
        return pin.getFrameJacobian(
            configuration.model, configuration.data, self.fk.eef_frame_id, pin.LOCAL_WORLD_ALIGNED
        )

    def _nullspace(self, jacobian: np.ndarray) -> tuple[np.ndarray, float, float]:
        """七轴对六维末端任务的自运动方向、可信度及近奇异附加阻尼。"""
        scaled = jacobian.copy()
        scaled[:3] /= self.ik.position_scale_m
        _, sigma, vt = np.linalg.svd(scaled)
        threshold = self.singularity_threshold * sigma[0]
        return vt[-1], min(1.0, sigma[-1] / threshold), max(0.0, threshold**2 - sigma[-1] ** 2)

    def _arm_shape(self, anchor: np.ndarray) -> _ArmShape:
        fk = self.fk
        jacobian = pin.computeFrameJacobian(fk.model, fk.data, anchor, fk.eef_frame_id, pin.LOCAL_WORLD_ALIGNED)
        n, confidence, _ = self._nullspace(jacobian)
        # 按段首自运动在肩肘、腕部的占比分组加权。腕部主导时仍能观测其偏移。
        axis = self.posture_cost_sq * n
        axis[:4] *= n[:4] @ n[:4]
        axis[4:] *= n[4:] @ n[4:]
        axis /= np.linalg.norm(axis)
        return _ArmShape(anchor, axis, confidence)

    def _shape_task(
        self, step: IKStep, current: _Candidate, n: np.ndarray, requested: float, weight: float
    ) -> LinearHolonomicTask:
        # 离段首越远、沿自运动方向的可用行程越短，越优先满足末端任务。
        shape, q = step.shape, current.q
        offset = shape.anchor - q
        locality = 1 / (1 + (offset @ offset) / self.ik.shape_radius_rad**2)
        lo, hi = self.limits.approach_joints.T
        clearance = np.minimum(q - lo, hi - q) / np.maximum(np.abs(n), 1e-6)
        weight *= locality * np.clip(clearance.min() / self.ik.shape_clearance_rad, 0, 1)

        # 限制本拍净回正量。静止噪声下只抑制新的偏移，不追赶已有偏差。
        ramp = (current.error - self.ik.shape_recovery_start) / (
            self.ik.shape_recovery_full - self.ik.shape_recovery_start
        )
        correction = float(shape.axis @ (shape.anchor - step.command))
        pull = min(requested, max(-requested, correction)) * min(1.0, max(0.0, ramp)) ** 2
        return LinearHolonomicTask(
            A=shape.axis[None],
            b=np.array([pull]),
            q_0=step.command,
            cost=float(self.ik.shape_cost * shape.confidence * weight),
        )

    def _posture_task(
        self, step: IKStep, q: np.ndarray, null_axis: np.ndarray, damping: float, rate_weight: float
    ) -> pink.PostureTask:
        """把关节阻尼和上拍速度先验合并到同一个对角二次代价。"""
        weight = self.posture_cost_sq + damping
        target = q
        if step.previous is not None and rate_weight > 0:
            # 削弱自运动惯性。两次求解都从本拍起点外推，临近停稳时撤去先验。
            rate = step.previous.target_rate
            prior = step.command + step.dt_s * (rate - (rate @ null_axis) * null_axis)
            cost = min(1.0, np.max(np.abs(rate)) / self.limits.speed) * (self.ik.rate_cost * rate_weight) ** 2
            weight = weight + cost
            target = q + (cost / weight) * (prior - q)
        self.posture_task.cost = np.sqrt(weight)
        self.posture_task.set_target(target)
        return self.posture_task

    def _pink_step(
        self, step: IKStep, current: _Candidate, limit: _StepLimit, task_limit: float, *, retry: bool
    ) -> np.ndarray | None:
        """首次没有进展时，第二次沿原始误差等比缩步，只保留阻尼与硬约束。"""
        dt = step.dt_s
        requested = min(current.error, task_limit)
        if retry:
            requested *= self.ik.retry_fraction
            ratio = requested / current.error
            dp, dr = ratio * current.dp, ratio * current.dr
        else:
            dp = _limit_norm(current.dp, self.ik.position_scale_m * task_limit)
            dr = _limit_norm(current.dr, task_limit)
        pose = current.transform
        self.frame_task.set_target(pin.SE3(pin.exp3(dr) @ pose[:3, :3], pose[:3, 3] + dp))

        n, confidence, damping = self._nullspace(limit.jacobian)
        activity = min(1.0, current.error / self.ik.fine_motion_error)
        damping *= max(self.ik.min_singular_damping_fraction, activity)
        # 精调和远距离追赶时都降低次任务权重，让末端优先。
        relative_step = 0.0 if retry else requested / max(self.ik.fine_motion_error, current.error)
        posture = self._posture_task(step, current.q, activity * confidence * n, damping, relative_step)
        tasks: list[pink.Task] = [self.frame_task, posture]
        if not retry:
            # 只在段首坐标仍能分辨当前自运动时施加引导。奇异点处主动放松。
            alignment = step.shape.axis @ n
            weight = relative_step * (confidence * alignment) ** 2
            tasks.append(self._shape_task(step, current, n, requested, weight))
        try:
            velocity = pink.solve_ik(
                self.configuration, tasks, dt, solver=self.ik.qp_solver, limits=[limit], primal_tol=1e-10
            )
        except (NoSolutionFound, NotWithinConfigurationLimits, QPError) as exc:
            raise IKReferenceError(f"Pink IK failed: {exc}") from exc

        # 七轴均为标量 revolute。按原始关节坐标积分，不做 ±π 折返。
        delta = velocity * dt
        lo, hi = limit.lower, limit.upper
        if delta.shape != lo.shape or not ((lo - 1e-9 <= delta) & (delta <= hi + 1e-9)).all():
            raise IKReferenceError("Pink IK returned an invalid joint step")
        # 远目标不接受几乎静止的解，精调时随残差减小门槛。
        if np.max(np.abs(delta)) < self.ik.min_step_fraction * requested * activity:
            return None
        return delta

    def _result(self, candidate: _Candidate, lower: np.ndarray, upper: np.ndarray) -> IKResult:
        try:
            robot_model.validate_arm_target(candidate.q, lower, upper)
        except robot_model.PositionLimitError as exc:
            raise IKReferenceError("IK target outside feasible range") from exc
        lo, hi = self.limits.workspace_with_tolerance.T
        xyz = candidate.transform[:3, 3]
        if ((xyz < lo) | (xyz > hi)).any():
            return IKResult(qpos=None, reason="final_eef_workspace")
        return IKResult(qpos=candidate.q.copy())
