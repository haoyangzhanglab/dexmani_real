from dataclasses import dataclass
from math import expm1, isfinite, sqrt
from typing import NamedTuple
import numpy as np
import pink
import pinocchio as pin
from pink.exceptions import NoSolutionFound, NotWithinConfigurationLimits
from pink.limits import Limit
from qpsolvers import available_solvers
from qpsolvers.exceptions import QPError
from dexmani_real.geometry.pose import Pose
from dexmani_real.kinematics import IKReferenceError, IKTargetRejected, robot_model
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.utils import reject_if, require

class IKLimits:
    """操作限位、模型限位和伺服预算在此相交，求解器只在交集内提议目标。"""

    def __init__(self, config, model):
        arm, environment = config.arm, config.environment
        self.ik = config.ik
        self.max_step = np.deg2rad(self.ik.max_joint_step_deg)
        self.max_tracking_error = np.deg2rad(self.ik.max_tracking_error_deg)

        # 内缩限位给插值留出余量，贴边时仍允许回撤。
        self.joints = np.column_stack((arm.joint_limit_lower, arm.joint_limit_upper))
        joint_margin = np.minimum(self.ik.joint_margin_rad, 0.25 * np.ptp(self.joints, axis=1))
        self.approach_joints = self.joints + np.column_stack((joint_margin, -joint_margin))

        self.workspace = np.reshape(environment.workspace, (2, 3)).T
        tolerance_m = environment.eef_workspace_tolerance_m
        expansion = np.array([-tolerance_m, tolerance_m])
        self.workspace_with_tolerance = environment.eef_bounds_m.T
        self.approach_workspace = self.workspace + self.ik.workspace_tolerance_fraction * expansion
        self.inner_workspace = self.workspace + self.ik.workspace_margin_m * np.array([1, -1])
        reject_if((self.inner_workspace[:, 0] >= self.inner_workspace[:, 1]).any(), "empty IK workspace")

        lower, upper = model.lowerPositionLimit, model.upperPositionLimit
        reject_if(not np.isfinite((lower, upper)).all() or (lower >= upper).any(), "invalid model joint limits")
        reject_if(
            ((self.joints[:, 0] < lower - 1e-5) | (self.joints[:, 1] > upper + 1e-5)).any(),
            "IK limits exceed URDF",
        )

        self.speed = min(
            np.deg2rad(self.ik.target_speed_deg_s),
            arm.max_joint_velocity_rad_per_s,
            float(model.velocityLimit.min()),
        )
        self.max_rate_change = self.ik.max_rate_change_ratio * self.speed

    def joint_bounds(self, step: "IKStep", jacobian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q, dt = step.command, step.dt_s
        xyz = step.transform[:3, 3]
        xyz_min, xyz_max = self.workspace.T
        to_lower = np.maximum(xyz - xyz_min, 0)
        to_upper = np.maximum(xyz_max - xyz, 0)

        # 靠近工作区边界时减速，限制转角和线性化误差。
        ramp = min(1.0, min(to_lower.min(), to_upper.min()) / self.ik.edge_slowdown_m)
        speed = self.speed - (1 - ramp) * max(0.0, self.speed - self.ik.edge_speed_rad_s)
        max_dq = min(self.max_step, speed * dt)

        # Ruckig 各轴独立制动，单关节对末端位移的贡献不能依赖其他轴抵消。
        jac_xyz = jacobian[:3]
        jac_abs = np.abs(jac_xyz)
        fraction = -expm1(-min(1.0, dt / self.ik.joint_normal_approach_s))

        def travel(sign: int) -> np.ndarray:
            # 每列对应一个关节，三个方向中最先触边的方向决定可用转角。
            clearance_m = np.where(sign * jac_xyz > 0, to_upper[:, None], to_lower[:, None])
            travel_rad = np.divide(
                clearance_m, jac_abs,
                out=np.full_like(jac_abs, np.inf),
                where=jac_abs != 0,
            ).min(axis=0)

            # 尚未跟上的同向位移也占用制动空间。
            travel_rad -= np.maximum(0, sign * step.tracking_error)
            return np.clip(fraction * travel_rad, 0, max_dq)

        q_min, q_max = _approach_bounds(q, self.approach_joints, dt, self.ik.joint_approach_s)
        lower = np.maximum(q - travel(-1), q_min)
        upper = np.minimum(q + travel(1), q_max)
        if step.previous is not None:
            lower = np.maximum(lower, q + dt * (step.previous.target_rate - self.max_rate_change))
            upper = np.minimum(upper, q + dt * (step.previous.target_rate + self.max_rate_change))
        return lower, upper

    def workspace_bounds(self, start, target, dt_s):
        lo, hi = _approach_bounds(start, self.approach_workspace, dt_s, self.ik.workspace_approach_s)
        xyz_min = np.maximum(lo, np.minimum(start, self.workspace[:, 0]))
        xyz_max = np.minimum(hi, np.maximum(start, self.workspace[:, 1]))

        # 为线性化误差留余量，但允许目标贴边。
        goal_min = np.maximum(xyz_min, np.minimum(target, self.inner_workspace[:, 0]))
        goal_max = np.minimum(xyz_max, np.maximum(target, self.inner_workspace[:, 1]))
        return xyz_min, xyz_max, goal_min, goal_max

def tracking_scale(delta: np.ndarray, error: np.ndarray, limit: float) -> float:
    room = np.maximum(0, limit - np.sign(delta) * error)
    travel = np.abs(delta)
    outside = travel > room
    return float(np.min(room[outside] / travel[outside], initial=1.0))

def _approach_bounds(position, limits, dt_s, approach_s):
    # 起点已越界时，仍允许原地保持或退回。
    fraction = dt_s / (dt_s + approach_s)
    lo, hi = limits.T
    lower = position + fraction * np.minimum(lo - position, 0)
    upper = position + fraction * np.maximum(hi - position, 0)
    return lower, upper

@dataclass(frozen=True)
class _StepLimit(Limit):
    jacobian: np.ndarray
    bounds: np.ndarray

    def compute_qp_inequalities(self, configuration, dt):
        # 增量边界已按实际 dt 计算，不能再乘一次时间步长。
        matrix = np.concatenate((configuration.tangent.eye, self.jacobian[:3]))
        return np.vstack((matrix, -matrix)), self.bounds

class IKReference(NamedTuple):
    command: np.ndarray
    submitted_ns: int
    target_rate: np.ndarray

class IKStep(NamedTuple):
    command: np.ndarray
    dt_s: float
    tracking_error: np.ndarray
    previous: IKReference | None
    transform: np.ndarray

    @property
    def eef_pose(self) -> Pose:
        return Pose(self.transform[:3, 3], pin.Quaternion(self.transform[:3, :3]).coeffs()[[3, 0, 1, 2]])

    def commit(self, submission) -> IKReference:
        command, published_ns = submission.command.arm_qpos, submission.arm_published_ns
        if submission.stage != "complete" or command is None or published_ns is None or published_ns <= 0:
            raise IKReferenceError("IK reference requires a fully submitted arm target")

        elapsed_s = self.dt_s if self.previous is None else (published_ns - self.previous.submitted_ns) * 1e-9
        reject_if(elapsed_s <= 0, "IK arm publication interval must be positive", IKReferenceError)
        return IKReference(command, published_ns, (command - self.command) / elapsed_s)

class DifferentialIK:
    """从实测或最近一次完整提交出发，求一拍受约束的 xArm7 目标。"""

    def __init__(self, config):
        self.ik = config.ik
        require("daqp" in available_solvers, "Pink IK needs daqp. Install dexmani_real[control].", RuntimeError)
        self.fk = XArm7Kinematics()
        model = self.fk.model
        self.limits = IKLimits(config, model)
        self.configuration = pink.Configuration(
            model, self.fk.data,
            np.asarray(config.arm.home_qpos, dtype=np.float64),
        )

        frame = model.frames[self.fk.eef_frame_id].name
        self.frame_task = pink.FrameTask(
            frame,
            position_cost=1 / self.ik.position_scale_m,
            orientation_cost=1.0,
            lm_damping=self.ik.lm_damping,
        )
        self.posture_task = pink.PostureTask(cost=self.ik.posture_cost)

    def prepare_step(self, previous, measured, *, control_ns, period_s):
        reject_if(not isfinite(period_s) or period_s <= 0, "invalid IK period", IKReferenceError)
        try:
            measured = robot_model.arm_reference_from_feedback(measured, *self.limits.joints.T)
        except ValueError as exc:
            raise IKReferenceError(f"invalid arm feedback: {exc}") from exc

        if previous is None:
            return IKStep(measured, period_s, np.zeros_like(measured), None, self.fk.forward(measured))

        elapsed_s = (control_ns - previous.submitted_ns) * 1e-9
        reject_if(elapsed_s < 0, "IK control time predates the previous submission", IKReferenceError)
        if not (np.abs(previous.target_rate) <= self.limits.max_rate_change).all():
            raise IKReferenceError("previous IK target rate does not permit a hold")

        # 持续跟随时从已提交目标起步，避免按滞后的实测位置重新起步造成跳变。
        error = previous.command - measured
        abs_error = np.abs(error)
        if (peak_rad := abs_error.max()) > self.limits.max_tracking_error + 1e-9:
            raise IKReferenceError(f"J{abs_error.argmax() + 1} tracking error {np.rad2deg(peak_rad):.2f}°")
        return IKStep(
            previous.command, min(elapsed_s, period_s),
            error, previous, self.fk.forward(previous.command),
        )

    def _qp_step(self, step: IKStep, position, rotation):
        """Pink 约束的是线性化位移。保留本拍允许的位置区间，供缩步后用 FK 复核。"""
        ik = self.ik
        configuration = self.configuration
        limits = self.limits
        q, dt = step.command, step.dt_s
        xyz = step.transform[:3, 3]

        configuration.update(q)
        jac = pin.getFrameJacobian(
            configuration.model,
            configuration.data,
            self.fk.eef_frame_id,
            pin.LOCAL_WORLD_ALIGNED,
        )

        q_min, q_max = limits.joint_bounds(step, jac)
        xyz_min, xyz_max, goal_min, goal_max = limits.workspace_bounds(xyz, position, dt)
        dx_min = ik.workspace_step_fraction * np.minimum(goal_min - xyz, 0)
        dx_max = ik.workspace_step_fraction * np.maximum(goal_max - xyz, 0)

        # 约束右端按 _StepLimit 的行序排列，先关节和末端上界，再取下界的负值。
        limit = _StepLimit(jac, np.concatenate((q_max - q, dx_max, q - q_min, -dx_min)))

        self.frame_task.set_target(pin.SE3(rotation, position))
        self.posture_task.set_target(q)

        # 奇异值按任务误差的相同尺度计算，避免直接混合平移与旋转。
        sigma = np.linalg.svd(np.vstack((jac[:3] / ik.position_scale_m, jac[3:])), compute_uv=False)
        damping = max(1e-12, (ik.singularity_threshold * sigma[0])**2 - sigma[-1]**2)

        try:
            tasks = [self.frame_task, self.posture_task]
            dq = dt * pink.solve_ik(
                configuration, tasks, dt,
                solver="daqp",
                damping=damping,
                limits=[limit],
                primal_tol=1e-10,
            )
        except (NoSolutionFound, NotWithinConfigurationLimits, QPError) as exc:
            raise IKReferenceError(f"Pink IK failed: {exc}") from exc

        require(
            dq.shape == q.shape and ((q_min - 1e-9 <= q + dq) & (q + dq <= q_max + 1e-9)).all(),
            "IK step",
            IKReferenceError,
        )
        scale = tracking_scale(dq, step.tracking_error, limits.max_tracking_error)
        return np.clip(q + scale * dq, q_min, q_max), scale, (xyz_min, xyz_max)

    def solve(self, target: Pose, step: IKStep) -> np.ndarray:
        rotation = pin.Quaternion(*target.q).matrix()

        def error(pose):
            dp = (target.p - pose[:3, 3]) / self.ik.position_scale_m
            dr = pin.log3(rotation @ pose[:3, :3].T)
            return sqrt(dp @ dp + dr @ dr)

        q_next, pose = step.command, step.transform
        initial_error = error(pose)
        require(isfinite(initial_error), "non-finite IK error")

        if step.dt_s and initial_error >= self.ik.goal_tolerance:
            q_next, scale, (xyz_min, xyz_max) = self._qp_step(step, target.p, rotation)
            pose = self.fk.forward(q_next)

            min_progress = self.ik.min_relative_progress_per_rad * initial_error * np.linalg.norm(q_next - step.command)
            progress = initial_error - error(pose)
            if not (
                progress > max(1e-10, min_progress)
                and ((xyz_min <= pose[:3, 3]) & (pose[:3, 3] <= xyz_max)).all()
            ):
                raise IKTargetRejected("ik_tracking_limit" if scale < 1 else "ik_no_progress")

        lo, hi = self.limits.workspace_with_tolerance.T
        require(((lo <= pose[:3, 3]) & (pose[:3, 3] <= hi)).all(), "final_eef_workspace", IKTargetRejected)
        return robot_model.validate_arm_target(q_next, *self.limits.joints.T)
