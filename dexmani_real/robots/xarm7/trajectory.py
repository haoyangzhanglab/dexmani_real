from math import radians, sqrt
from typing import NamedTuple
import numpy as np
import ruckig
from dexmani_real.configs.real import XArm7Config
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.home_collision import LIFT_SPEED_DEG_S
from dexmani_real.kinematics.robot_model import ARM_DOF
from dexmani_real.robots.errors import HomePathRejected, HomeTimeout
from dexmani_real.robots.xarm7.protocol import ARM_HOME_TIMEOUT_S
from dexmani_real.utils import reject_if, require

_POSITION_ROUNDOFF_RAD = 1e-12

class ArmTrajectory:
    """Ruckig 生成下一拍的候选参考，SDK 发送成功后才推进轨迹。"""

    def __init__(self, cfg: XArm7Config, q: np.ndarray, v: np.ndarray) -> None:
        self.lower = np.asarray(cfg.joint_limit_lower)
        self.upper = np.asarray(cfg.joint_limit_upper)
        self.sample_bounds = self.lower - _POSITION_ROUNDOFF_RAD, self.upper + _POSITION_ROUNDOFF_RAD

        self.otg = ruckig.Ruckig(ARM_DOF, 1 / cfg.servo_hz)
        self.input = ruckig.InputParameter(ARM_DOF)
        self.output = ruckig.OutputParameter(ARM_DOF)
        self.input.max_velocity = [cfg.max_joint_velocity_rad_per_s] * ARM_DOF
        self.input.max_acceleration = [radians(cfg.max_joint_acceleration_deg_per_s2)] * ARM_DOF
        self.input.max_jerk = [radians(cfg.max_joint_jerk_deg_per_s3)] * ARM_DOF
        self.input.target_velocity = [0.0] * ARM_DOF
        self.set_start(q, v)

    def set_start(self, q: np.ndarray, v: np.ndarray) -> None:
        self.input.current_position = robot_model.arm_reference_from_feedback(
            q, self.lower, self.upper,
        ).tolist()
        reject_if(
            np.any(np.abs(v) > self.input.max_velocity[0] + 1e-08),
            "initial arm velocity exceeds limit",
        )

        # 起点与目标重合时，微小速度噪声会干扰 Ruckig 的相位同步。
        self.input.current_velocity = np.where(np.abs(v) < 1e-12, 0.0, v).tolist()
        self.input.target_position = self.input.current_position

    def propose(self, goal: np.ndarray | None) -> np.ndarray:
        # 保持时各关节独立制动，避免继续追赶旧位置目标。
        if goal is None:
            self.input.control_interface = ruckig.ControlInterface.Velocity
            self.input.synchronization = ruckig.Synchronization.No
        else:
            self.input.control_interface = ruckig.ControlInterface.Position
            self.input.synchronization = ruckig.Synchronization.Phase
            self.input.target_position = goal.tolist()

        result = self.otg.update(self.input, self.output)
        require(result in (ruckig.Result.Working, ruckig.Result.Finished), f"Ruckig: {result}")
        if self.output.new_calculation:
            validate_extrema(self.output.trajectory, self.input.current_position, self.lower, self.upper)

        # 连续轨迹已通过极值检查，仅修正采样点的舍入越界。
        q = robot_model.validate_arm_target(self.output.new_position, *self.sample_bounds)
        return np.clip(q, self.lower, self.upper)

    def commit(self, q: np.ndarray) -> None:
        self.output.pass_to_input(self.input)
        self.input.current_position = q.tolist()

def _stationary_times(v, a, j) -> tuple[float, ...]:
    # 恒 jerk 段内，位置极值只能出现在端点或 v(t) = v + at + jt²/2 的零点。
    if j == 0:
        return (-v / a,) if a != 0 else ()
    discriminant = a * a - 2 * j * v
    if discriminant < 0:
        return ()
    root = sqrt(discriminant)
    return ((-a - root) / j, (-a + root) / j)

def validate_extrema(trajectory, start, lower, upper):
    # Ruckig 的 position_extrema 可能漏掉恒加速度段的极值。
    for joint, profile in enumerate(trajectory.profiles[0]):
        positions = [start[joint], *profile.p]
        for segment in (profile.brake, profile):
            # 主轨迹的 p、v、a 比 t 多一个终点，已通过 profile.p 纳入检查。
            for p, v, a, j, t in zip(segment.p, segment.v, segment.a, segment.j, segment.t, strict=False):
                if t == 0:
                    continue

                positions.append(p)
                positions.extend(
                    p + tau * (v + tau * (a / 2 + tau * j / 6))
                    for tau in _stationary_times(v, a, j)
                    if 0 < tau < t
                )

        require(np.isfinite(positions).all(), "non-finite Ruckig profile", RuntimeError)
        if (
            min(positions) < lower[joint] - _POSITION_ROUNDOFF_RAD
            or max(positions) > upper[joint] + _POSITION_ROUNDOFF_RAD
        ):
            raise robot_model.PositionLimitError(
                f"reference braking/position extremum outside joint {joint + 1} limits"
            )

class HomeTrajectory(NamedTuple):
    curve: ruckig.Trajectory
    samples: np.ndarray
    speed: float
    acceleration: float

def plan_home(cfg: XArm7Config, q: np.ndarray, v: np.ndarray, check, *, lift_target=None) -> HomeTrajectory:
    check()
    target = np.asarray(cfg.home_qpos)
    home_speed_rad_s = min(radians(cfg.home_speed_deg_s), cfg.max_joint_velocity_rad_per_s)
    if lift_target is not None:
        target = robot_model.validate_arm_target(lift_target, cfg.joint_limit_lower, cfg.joint_limit_upper)
        home_speed_rad_s = min(home_speed_rad_s, radians(LIFT_SPEED_DEG_S))
    reject_if(np.any(np.abs(v) > home_speed_rad_s), "HOME initial overspeed", HomePathRejected)

    planner = ArmTrajectory(cfg, q, v)
    params = planner.input
    if lift_target is not None:
        params.synchronization = ruckig.Synchronization.Phase
    params.target_position, params.max_velocity = list(target), [home_speed_rad_s] * ARM_DOF
    params.max_jerk = [np.deg2rad(min(cfg.max_joint_jerk_deg_per_s3, 3000))] * ARM_DOF
    params.duration_discretization = ruckig.DurationDiscretization.Discrete

    trajectory = ruckig.Trajectory(ARM_DOF)
    result = planner.otg.calculate(params, trajectory)
    reject_if(
        result not in (ruckig.Result.Working, ruckig.Result.Finished),
        f"Ruckig HOME {result}", RuntimeError,
    )
    check()

    reject_if(trajectory.duration > ARM_HOME_TIMEOUT_S, "HOME trajectory exceeds motion budget", HomeTimeout)
    try:
        validate_extrema(trajectory, q, planner.lower, planner.upper)
    except robot_model.PositionLimitError as exc:
        raise HomePathRejected(str(exc)) from exc

    n_steps = round(trajectory.duration * cfg.servo_hz)
    require(n_steps > 0, "empty HOME trajectory", HomePathRejected)
    samples = np.array([trajectory.at_time(i / cfg.servo_hz)[0] for i in range(n_steps + 1)])
    np.clip(samples, planner.lower, planner.upper, out=samples)
    samples[-1] = target
    if lift_target is not None:
        peak = np.max(np.abs(np.diff(samples, axis=0))) * cfg.servo_hz
        require(peak <= home_speed_rad_s + 1e-9, "HOME lift speed", HomePathRejected)
    check()
    return HomeTrajectory(trajectory, samples, home_speed_rad_s, params.max_acceleration[0])
