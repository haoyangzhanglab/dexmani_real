"""xArm7 Pink 微分逆运动学。返回本拍可提交的关节目标，不表示已到达请求位姿。"""

from __future__ import annotations

from dataclasses import dataclass
from math import expm1, isfinite, sqrt
from typing import TYPE_CHECKING

import numpy as np
import pink
import pinocchio as pin
from pink.exceptions import NoSolutionFound, NotWithinConfigurationLimits
from pink.limits import Limit
from qpsolvers import available_solvers
from qpsolvers.exceptions import QPError

from dexmani_real.geometry.pose import XYZW_TO_WXYZ, Pose
from dexmani_real.kinematics import IKReferenceError, robot_model
from dexmani_real.kinematics.forward import XArm7Kinematics

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig
    from dexmani_real.robots.commands import CommandSubmission


class IKLimits:
    """操作限位、模型限位和伺服预算在此相交，求解器只在交集内提议目标。"""

    def __init__(self, config: RealConfig, model):
        arm, motion, environment = config.arm, config.motion, config.environment
        self.ik = config.ik
        self.max_step = np.deg2rad(motion.ik_max_joint_step_deg)
        self.max_tracking_error = np.deg2rad(motion.ik_max_tracking_error_deg)
        self.joints = np.column_stack((arm.joint_limit_lower, arm.joint_limit_upper))
        # 给伺服插值留余量。已在边缘的关节仍可保持或向内运动。
        margin = np.minimum(self.ik.joint_margin_rad, 0.25 * (self.joints[:, 1] - self.joints[:, 0]))
        self.approach_joints = self.joints + np.column_stack((margin, -margin))
        self.workspace = environment.workspace.as_array()
        tolerance = environment.eef_workspace_tolerance_m
        margin = np.array([-tolerance, tolerance])
        self.workspace_with_tolerance = self.workspace + margin
        self.approach_workspace = self.workspace + self.ik.workspace_tolerance_fraction * margin
        inset = motion.ik_workspace_margin_m
        self.inner_workspace = self.workspace + np.array([inset, -inset])
        if (self.inner_workspace[:, 0] >= self.inner_workspace[:, 1]).any():
            raise ValueError("ik_workspace_margin_m leaves no interior workspace")
        lower, upper = model.lowerPositionLimit, model.upperPositionLimit
        if not np.isfinite((lower, upper)).all() or (lower >= upper).any():
            raise ValueError("arm model requires finite ordered joint limits")
        if ((self.joints[:, 0] < lower - 1e-5) | (self.joints[:, 1] > upper + 1e-5)).any():
            raise ValueError("operational limits exceed model limits")
        self.speed = min(
            np.deg2rad(motion.ik_target_speed_deg_s), arm.max_joint_velocity_rad_per_s, float(model.velocityLimit.min())
        )
        self.max_rate_change = motion.ik_max_rate_change_ratio * self.speed

    def joint_bounds(self, step: IKStep, xyz: np.ndarray, jacobian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q, dt = step.command, step.dt_s
        lo, hi = self.workspace.T
        left, right = np.maximum(xyz - lo, 0), np.maximum(hi - xyz, 0)
        # 靠近任一面时整体减速，限制短力臂处的转角和线性化误差。
        distance = min(left.min(), right.min())
        ramp = min(1.0, distance / self.ik.edge_slowdown_m)
        speed = self.speed - (1 - ramp) * max(0.0, self.speed - self.ik.edge_speed_rad_s)
        delta = min(self.max_step, speed * dt)

        # Ruckig 各轴独立制动。限制单个关节朝各面的位移贡献，不能依赖其他轴同步抵消。
        linear = jacobian[:3]
        lever = np.abs(linear)
        # 按剩余行程指数减速。一拍最多前进一个时间常数，低频时仍保留制动余量。
        fraction = -expm1(-min(1.0, dt / self.ik.joint_normal_approach_s))

        def travel(sign: int) -> np.ndarray:
            room = np.where(sign * linear > 0, right[:, None], left[:, None])
            angles = np.divide(room, lever, out=np.full_like(lever, np.inf), where=lever != 0)
            available = angles.min(axis=0)
            # 同向尚未跟上的位移也占用制动空间，反向退回不扣减。
            available -= np.maximum(0, sign * step.tracking_error)
            return np.clip(fraction * available, 0, delta)

        lo, hi = _approach_bounds(q, self.approach_joints, dt, self.ik.joint_approach_s)
        # 参考和内缩边界均在操作限位内，所有约束都允许原地保持。
        lower = np.maximum(q - travel(-1), lo)
        upper = np.minimum(q + travel(1), hi)
        if step.previous is not None:
            # 约束相对上一提交的净位移。缩步和延迟发布只会把速度拉向零。
            lower = np.maximum(lower, q + dt * (step.previous.target_rate - self.max_rate_change))
            upper = np.minimum(upper, q + dt * (step.previous.target_rate + self.max_rate_change))
        return lower, upper

    def workspace_bounds(self, start, target, dt_s):
        # FK 按名义边界验收，已越界的轴只能保持或退回。线性化留出余量，但不挡住贴边目标。
        lo, hi = _approach_bounds(start, self.approach_workspace, dt_s, self.ik.workspace_approach_s)
        xyz_min = np.maximum(lo, np.minimum(start, self.workspace[:, 0]))
        xyz_max = np.minimum(hi, np.maximum(start, self.workspace[:, 1]))
        goal_min = np.maximum(xyz_min, np.minimum(target, self.inner_workspace[:, 0]))
        goal_max = np.minimum(xyz_max, np.maximum(target, self.inner_workspace[:, 1]))
        return xyz_min, xyz_max, goal_min, goal_max


def tracking_scale(delta: np.ndarray, error: np.ndarray, limit: float) -> float:
    room = np.maximum(0, limit - np.sign(delta) * error)
    travel = np.abs(delta)
    outside = travel > room
    if not outside.any():
        return 1.0
    return float(np.min(room[outside] / travel[outside]))


def _approach_bounds(position, limits, dt_s, approach_s):
    fraction = dt_s / (dt_s + approach_s)
    lo, hi = limits.T
    return position + fraction * np.minimum(lo - position, 0), position + fraction * np.maximum(hi - position, 0)


@dataclass(frozen=True)
class _StepLimit(Limit):
    jacobian: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    xyz_lower: np.ndarray
    xyz_upper: np.ndarray

    def compute_qp_inequalities(self, configuration, dt):
        # 增量边界已包含实际 dt、URDF 和操作限速。
        matrix = np.concatenate((configuration.tangent.eye, self.jacobian[:3]))
        bounds = np.concatenate((self.upper, self.xyz_upper, -self.lower, -self.xyz_lower))
        return np.concatenate((matrix, -matrix)), bounds


@dataclass(kw_only=True)
class IKResult:
    qpos: np.ndarray | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class IKReference:
    command: np.ndarray
    submitted_ns: int
    target_rate: np.ndarray


@dataclass(frozen=True, slots=True)
class IKStep:
    command: np.ndarray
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
        command, published = submission.command.arm_qpos, submission.arm_published_ns
        if submission.stage != "complete" or command is None or published is None or published <= 0:
            raise IKReferenceError("IK reference requires a fully submitted arm target")
        elapsed = self.dt_s if self.previous is None else (published - self.previous.submitted_ns) * 1e-9
        if elapsed <= 0:
            raise IKReferenceError("IK arm publication interval must be positive")
        return IKReference(command, published, (command - self.command) / elapsed)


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

    def prepare_step(self, previous, measured, *, control_ns, period_s):
        if not isfinite(period_s) or period_s <= 0:
            raise IKReferenceError("IK control period must be finite and positive")
        try:
            measured = robot_model.arm_reference_from_feedback(measured, *self.limits.joints.T)
        except ValueError as exc:
            raise IKReferenceError(f"invalid arm feedback: {exc}") from exc
        if previous is None:
            return IKStep(measured, period_s, np.zeros_like(measured), None, self.fk.forward(measured))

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
        return IKStep(previous.command, min(elapsed, period_s), error, previous, self.fk.forward(previous.command))

    def solve(self, target: Pose, step: IKStep) -> IKResult:
        ik, q, dt = self.ik, step.command, step.dt_s
        rotation = pin.Quaternion(*target.q).matrix()

        def error(pose):
            dp = (target.p - pose[:3, 3]) / ik.position_scale_m
            dr = pin.log3(rotation @ pose[:3, :3].T)
            return sqrt(dp @ dp + dr @ dr)

        initial = error(step.transform)
        if not isfinite(initial):
            raise ValueError("non-finite IK error")
        candidate = q
        if dt and initial >= ik.goal_tolerance:
            config = self.configuration
            config.update(q)
            jac = pin.getFrameJacobian(config.model, config.data, self.fk.eef_frame_id, pin.LOCAL_WORLD_ALIGNED)
            xyz = step.transform[:3, 3]
            lo, hi = self.limits.joint_bounds(step, xyz, jac)
            left, right, goal_lo, goal_hi = self.limits.workspace_bounds(xyz, target.p, dt)
            limit = _StepLimit(
                jac,
                lo - q,
                hi - q,
                ik.workspace_step_fraction * np.minimum(goal_lo - xyz, 0),
                ik.workspace_step_fraction * np.maximum(goal_hi - xyz, 0),
            )
            self.frame_task.set_target(pin.SE3(rotation, target.p))
            self.posture_task.set_target(q)
            sigma = np.linalg.svd(np.vstack((jac[:3] / ik.position_scale_m, jac[3:])), compute_uv=False)
            damping = max(1e-12, (self.singularity_threshold * sigma[0]) ** 2 - sigma[-1] ** 2)
            try:
                delta = (
                    pink.solve_ik(
                        config,
                        [self.frame_task, self.posture_task],
                        dt,
                        solver=ik.qp_solver,
                        damping=damping,
                        limits=[limit],
                        primal_tol=1e-10,
                    )
                    * dt
                )
            except (NoSolutionFound, NotWithinConfigurationLimits, QPError) as exc:
                raise IKReferenceError(f"Pink IK failed: {exc}") from exc
            if delta.shape != q.shape or not ((lo - 1e-9 <= q + delta) & (q + delta <= hi + 1e-9)).all():
                raise IKReferenceError("invalid Pink joint step")
            scale = tracking_scale(delta, step.tracking_error, self.limits.max_tracking_error)
            candidate = np.clip(q + scale * delta, lo, hi)
            pose = self.fk.forward(candidate)
            minimum = ik.min_relative_progress_per_rad * initial * np.linalg.norm(candidate - q)
            if not (
                initial - error(pose) > max(1e-10, minimum) and ((left <= pose[:3, 3]) & (pose[:3, 3] <= right)).all()
            ):
                return IKResult(qpos=None, reason="ik_tracking_limit" if scale < 1 else "ik_no_progress")
        else:
            pose = step.transform
        lo, hi = self.limits.workspace_with_tolerance.T
        if not ((lo <= pose[:3, 3]) & (pose[:3, 3] <= hi)).all():
            return IKResult(qpos=None, reason="final_eef_workspace")
        return IKResult(qpos=robot_model.validate_arm_target(candidate, *self.limits.joints.T))
