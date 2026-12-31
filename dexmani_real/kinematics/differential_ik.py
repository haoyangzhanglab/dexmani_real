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

_EDGE_EPS_M = 1e-8
_INWARD_STEP_M = 5e-5
_INWARD_LIMIT_M = 1e-4
_ROTATION_STEP_RAD = 1e-4
_ROTATION_LIMIT_RAD = np.deg2rad(0.05)

class IKLimits:
    """每拍可用行程同时受关节限位、工作区和伺服速度约束。"""

    def __init__(self, config, model):
        arm, env = config.arm, config.environment
        self.ik = config.ik
        self.max_step = np.deg2rad(self.ik.max_joint_step_deg)
        self.max_tracking_error = np.deg2rad(
            min(self.ik.max_tracking_error_deg, arm.max_tracking_error_deg or np.inf)
        )

        # 内缩限位给插值留出余量，贴边时仍允许回撤。
        self.joints = np.column_stack((arm.joint_limit_lower, arm.joint_limit_upper))
        joint_margin = np.minimum(self.ik.joint_margin_rad, 0.25 * np.ptp(self.joints, axis=1))
        self.approach_joints = self.joints + np.column_stack((joint_margin, -joint_margin))

        # 目标、线性化步长和最终 FK 分别使用不同的边界余量。
        self.workspace = np.reshape(env.workspace, (2, 3)).T
        tolerance_m = env.eef_workspace_tolerance_m
        expansion = np.array([-tolerance_m, tolerance_m])
        self.workspace_with_tolerance = env.eef_bounds_m.T
        self.approach_workspace = self.workspace + self.ik.workspace_tolerance_fraction * expansion
        self.inner_workspace = self.workspace + self.ik.workspace_margin_m * np.array([1, -1])
        reject_if((self.inner_workspace[:, 0] >= self.inner_workspace[:, 1]).any(), "empty IK workspace")

        lower, upper = model.lowerPositionLimit, model.upperPositionLimit
        reject_if(
            not np.isfinite((lower, upper)).all() or (lower >= upper).any(),
            "invalid model joint limits",
        )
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
        q, dt_s = step.command, step.dt_s
        xyz = step.transform[:3, 3]
        xyz_min, xyz_max = self.workspace.T
        to_lower = np.maximum(xyz - xyz_min, 0)
        to_upper = np.maximum(xyz_max - xyz, 0)

        # 靠近工作区边界时减速，限制转角和线性化误差。
        ramp = min(1.0, min(to_lower.min(), to_upper.min()) / self.ik.edge_slowdown_m)
        speed = self.speed - (1 - ramp) * max(0.0, self.speed - self.ik.edge_speed_rad_s)
        max_dq = min(self.max_step, speed * dt_s)

        # Ruckig 各轴独立制动，不能依赖其他关节抵消末端位移。
        jac_xyz = jacobian[:3]
        jac_abs = np.abs(jac_xyz)
        fraction = -expm1(-min(1.0, dt_s / self.ik.joint_normal_approach_s))

        def joint_travel(sign: int) -> np.ndarray:
            # 每列取最先触边的方向，给该关节独立制动留出距离。
            clearance_m = np.where(sign * jac_xyz > 0, to_upper[:, None], to_lower[:, None])
            travel_rad = np.divide(
                clearance_m, jac_abs,
                out=np.full_like(jac_abs, np.inf),
                where=jac_abs != 0,
            ).min(axis=0)

            # 尚未跟上的同向位移也占用制动空间。
            travel_rad -= np.maximum(0, sign * step.tracking_error)
            return np.clip(fraction * travel_rad, 0, max_dq)

        q_min, q_max = _approach_bounds(q, self.approach_joints, dt_s, self.ik.joint_approach_s)
        lower = np.maximum(q - joint_travel(-1), q_min)
        upper = np.minimum(q + joint_travel(1), q_max)

        if step.previous is not None:
            lower = np.maximum(lower, q + dt_s * (step.previous.target_rate - self.max_rate_change))
            upper = np.minimum(upper, q + dt_s * (step.previous.target_rate + self.max_rate_change))

        # 单轴跟踪饱和时，让 QP 继续利用其余关节。空交集不能交给求解器。
        measured = q - step.tracking_error
        lower = np.maximum(lower, measured - self.max_tracking_error)
        upper = np.minimum(upper, measured + self.max_tracking_error)
        require((lower <= upper).all(), "empty IK joint bounds", IKReferenceError)
        return lower, upper

    def workspace_step(self, start, target, dt_s):
        lo, hi = _approach_bounds(start, self.approach_workspace, dt_s, self.ik.workspace_approach_s)
        xyz_min = np.maximum(lo, np.minimum(start, self.workspace[:, 0]))
        xyz_max = np.minimum(hi, np.maximum(start, self.workspace[:, 1]))

        # 为线性化误差留余量，但允许目标贴边。
        goal_min = np.maximum(xyz_min, np.minimum(target, self.inner_workspace[:, 0]))
        goal_max = np.minimum(xyz_max, np.maximum(target, self.inner_workspace[:, 1]))
        fraction = self.ik.workspace_step_fraction
        dp = np.clip(
            target - start,
            fraction * np.minimum(goal_min - start, 0),
            fraction * np.maximum(goal_max - start, 0),
        )
        return dp, (xyz_min, xyz_max)

class _Edge(NamedTuple):
    axis: int
    inward: int
    wall: float
    tangent_distance: float

    @classmethod
    def for_target(cls, workspace, xyz, target):
        # 名义区外由 workspace_step 限制回撤方向，不要求一拍内越过边界。
        clearance = (xyz[:, None] - workspace) * (1, -1)
        if clearance.min() < -_EDGE_EPS_M:
            return None
        faces = np.argwhere(clearance <= _INWARD_LIMIT_M)
        if len(faces) != 1:
            return None
        axis, side = faces[0]
        wall = workspace[axis, side]
        # 点动未指定的轴保持上一拍坐标，绝对目标则仍指向原始边界。
        if min(abs(target[axis] - wall), abs(target[axis] - xyz[axis])) > _EDGE_EPS_M:
            return None
        distance = np.linalg.norm(np.delete(target - xyz, axis))
        return cls(axis, 1 - 2 * side, wall, float(distance))

    def can_retry(self, xyz):
        return abs(xyz[self.axis] - self.wall) <= _EDGE_EPS_M and self.tangent_distance > _EDGE_EPS_M

    def check(self, position, target, *, recovery):
        offset = self.inward * (position[self.axis] - self.wall)
        if not 0 <= offset <= _INWARD_LIMIT_M:
            return False
        if not recovery:
            return True
        after = np.linalg.norm(np.delete(target - position, self.axis))
        return self.tangent_distance - after > 1e-10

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
        # 边界已经是本拍的位移，不能再乘时间步长。
        matrix = np.concatenate((configuration.tangent.eye, self.jacobian))
        return np.vstack((matrix, -matrix)), self.bounds

class IKReference(NamedTuple):
    """用相邻完整提交的臂目标和发布时间估计目标速度。"""

    command: np.ndarray
    submitted_ns: int
    target_rate: np.ndarray

class IKStep(NamedTuple):
    command: np.ndarray
    dt_s: float
    tracking_error: np.ndarray
    previous: IKReference | None
    transform: np.ndarray  # T_base_from_eef

    @property
    def eef_pose(self) -> Pose:
        position = self.transform[:3, 3]
        quat_xyzw = pin.Quaternion(self.transform[:3, :3]).coeffs()
        return Pose(position, quat_xyzw[[3, 0, 1, 2]])

    def commit(self, submission) -> IKReference:
        command, published_ns = submission.command.arm_qpos, submission.arm_published_ns
        if submission.stage != "complete" or command is None or published_ns is None or published_ns <= 0:
            raise IKReferenceError("IK reference requires a fully submitted arm target")
        return self.reference_at(command, published_ns)

    def reference_at(self, command: np.ndarray, published_ns: int) -> IKReference:
        """按发布时间推算目标速度。离线预检使用模拟时间，在线只经 commit 更新。"""
        elapsed_s = (
            self.dt_s if self.previous is None
            else (published_ns - self.previous.submitted_ns) * 1e-9
        )
        reject_if(elapsed_s <= 0, "IK arm publication interval must be positive", IKReferenceError)
        return IKReference(command, published_ns, (command - self.command) / elapsed_s)

class DifferentialIK:
    """从实测或最近一次完整提交出发，求一拍受约束的 xArm7 目标。"""

    def __init__(self, config):
        self.ik = config.ik
        require(
            "daqp" in available_solvers,
            "Pink IK needs daqp. Install dexmani_real[control].",
            RuntimeError,
        )

        self.fk = XArm7Kinematics()
        model = self.fk.model
        self.limits = IKLimits(config, model)
        self.configuration = pink.Configuration(
            model, self.fk.data, np.asarray(config.arm.home_qpos),
            forward_kinematics=False,
        )

        self.frame_task = pink.FrameTask(
            model.frames[self.fk.eef_frame_id].name,
            position_cost=1 / self.ik.position_scale_m,
            orientation_cost=1.0,
            lm_damping=self.ik.lm_damping,
        )
        self.task_weights = np.asarray(self.frame_task.cost, dtype=np.float64).reshape(6, 1)

    def prepare_step(
        self,
        previous: IKReference | None,
        measured: np.ndarray,
        *,
        control_ns: int,
        period_s: float,
    ) -> IKStep:
        reject_if(not isfinite(period_s) or period_s <= 0, "invalid IK period", IKReferenceError)
        try:
            measured = robot_model.arm_reference_from_feedback(measured, *self.limits.joints.T)
        except ValueError as exc:
            raise IKReferenceError(f"invalid arm feedback: {exc}") from exc

        q, dt_s = measured, period_s
        if previous is not None:
            elapsed_s = (control_ns - previous.submitted_ns) * 1e-9
            reject_if(elapsed_s < 0, "IK control time predates the previous submission", IKReferenceError)
            if not (np.abs(previous.target_rate) <= self.limits.max_rate_change).all():
                raise IKReferenceError("previous IK target rate does not permit a hold")

            # 实测位置有滞后，连续求解从已提交目标起步以免回跳。
            q, dt_s = previous.command, min(elapsed_s, period_s)

        tracking_error = q - measured
        abs_error_rad = np.abs(tracking_error)
        if (peak_rad := abs_error_rad.max()) > self.limits.max_tracking_error + 1e-9:
            raise IKReferenceError(f"J{abs_error_rad.argmax() + 1} tracking error {np.rad2deg(peak_rad):.2f}°")

        # 候选解的 FK 用独立的 Data，避免覆盖起点的位姿和雅可比。
        self.configuration.update(q)
        transform = self.configuration.data.oMf[self.fk.eef_frame_id].homogeneous
        return IKStep(
            self.configuration.q, dt_s,
            tracking_error=tracking_error,
            previous=previous,
            transform=transform,
        )

    def _damping(self, jacobian: np.ndarray, threshold: float | None) -> float:
        # 奇异值沿用任务权重，避免直接比较米和弧度。
        sigma = np.linalg.svd(self.task_weights * jacobian, compute_uv=False)
        threshold = self.ik.singularity_threshold if threshold is None else threshold
        require(0 < threshold < 1, "invalid IK singularity threshold", IKReferenceError)
        return self.ik.joint_damping + max(0.0, (threshold * sigma[0])**2 - sigma[-1]**2)

    def _qp_step(self, step: IKStep, jacobian, joint_bounds, task_bounds, damping) -> np.ndarray:
        q, dt_s = step.command, step.dt_s
        q_min, q_max = joint_bounds
        forward, backward = task_bounds
        bounds = np.concatenate((q_max - q, forward, q - q_min, backward))

        try:
            dq = dt_s * pink.solve_ik(
                self.configuration, [self.frame_task], dt_s,
                solver="daqp",
                damping=damping,
                limits=[_StepLimit(jacobian, bounds)],
                primal_tol=1e-10,
            )
        except (NoSolutionFound, NotWithinConfigurationLimits, QPError) as exc:
            raise IKReferenceError(f"Pink IK failed: {exc}") from exc

        require(dq.shape == q.shape, "invalid IK step shape", IKReferenceError)
        candidate = q + dq
        require(((q_min - 1e-9 <= candidate) & (candidate <= q_max + 1e-9)).all(), "IK step", IKReferenceError)

        return np.clip(candidate, q_min, q_max)

    def solve(self, target: Pose, step: IKStep, *, singularity_threshold: float | None = None) -> np.ndarray:
        require(step.command is self.configuration.q, "stale IK step", IKReferenceError)
        target_rot = pin.Quaternion(*target.q).matrix()

        def residual(pose: np.ndarray) -> tuple[float, np.ndarray]:
            dp = (target.p - pose[:3, 3]) / self.ik.position_scale_m
            dr = pin.log3(target_rot @ pose[:3, :3].T)
            return sqrt(dp @ dp + dr @ dr), dr

        q = step.command
        xyz = step.transform[:3, 3]
        initial_error, dr = residual(step.transform)
        require(isfinite(initial_error), "non-finite IK error")
        lo, hi = self.limits.workspace_with_tolerance.T
        if not step.dt_s or initial_error < self.ik.goal_tolerance:
            require(((lo <= xyz) & (xyz <= hi)).all(), "final_eef_workspace", IKTargetRejected)
            return robot_model.validate_arm_target(q, *self.limits.joints.T)

        jacobian = pin.getFrameJacobian(
            self.configuration.model, self.configuration.data,
            self.fk.eef_frame_id, pin.LOCAL_WORLD_ALIGNED,
        )
        joint_bounds = self.limits.joint_bounds(step, jacobian)
        dp, (xyz_min, xyz_max) = self.limits.workspace_step(xyz, target.p, step.dt_s)
        delta = np.concatenate((dp, dr))
        task_bounds = np.maximum(delta, 0), np.maximum(-delta, 0)
        self.frame_task.set_target(pin.SE3(target_rot, target.p))
        damping = self._damping(jacobian, singularity_threshold)

        edge = _Edge.for_target(self.limits.workspace, xyz, target.p)
        angle_rad = np.linalg.norm(dr)

        def acceptable(candidate, *, recovery=False):
            dq = candidate - q
            tracking = np.abs(step.tracking_error + dq)
            require((tracking <= self.limits.max_tracking_error + 1e-9).all(), "IK tracking", IKReferenceError)

            pose = self.fk.forward(candidate)
            position = pose[:3, 3]
            if not ((xyz_min <= position) & (position <= xyz_max) & (lo <= position) & (position <= hi)).all():
                return False

            final_error, rotation = residual(pose)
            min_progress = self.ik.min_relative_progress_per_rad * initial_error * np.linalg.norm(dq)
            if not isfinite(final_error) or initial_error - final_error <= max(1e-10, min_progress):
                return False

            if edge is not None:
                if not edge.check(position, target.p, recovery=recovery):
                    return False
                # 继续贴边时同样相对原姿态验收，不能逐拍累计放宽。
                if angle_rad <= _ROTATION_LIMIT_RAD and np.linalg.norm(rotation) > _ROTATION_LIMIT_RAD:
                    return False
            return True

        candidate = self._qp_step(step, jacobian, joint_bounds, task_bounds, damping)
        if acceptable(candidate):
            return candidate

        if np.linalg.norm(candidate - q) > 1e-9:
            half = q + 0.5 * (candidate - q)
            if acceptable(half):
                return half
        elif edge is not None and edge.can_retry(xyz):
            # 贴边停滞时仅放宽任务方向，仍按原目标和关节约束验收。
            forward, backward = task_bounds
            forward[edge.axis] = _INWARD_STEP_M if edge.inward > 0 else 0
            backward[edge.axis] = _INWARD_STEP_M if edge.inward < 0 else 0
            if angle_rad <= 1e-6:
                forward[3:] = backward[3:] = _ROTATION_STEP_RAD

            retry = self._qp_step(step, jacobian, joint_bounds, task_bounds, damping)
            if acceptable(retry, recovery=True):
                return retry

        saturated = np.abs(step.tracking_error + candidate - q) >= self.limits.max_tracking_error - 1e-9
        raise IKTargetRejected("ik_tracking_limit" if saturated.any() else "ik_no_progress")
