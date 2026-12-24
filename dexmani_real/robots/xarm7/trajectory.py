from math import sqrt

import numpy as np
import ruckig

from dexmani_real.configs.real import XArm7Config
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.robot_model import ARM_DOF
from dexmani_real.robots.commands import HomePathRejected, HomeTimeout
from dexmani_real.robots.xarm7.protocol import ARM_HOME_TIMEOUT_S
from dexmani_real.utils import reject_if, require

# 仅容纳轨迹计算的浮点舍入误差（rad），不是运动或到位容差。
_POSITION_ROUNDOFF_RAD = 1e-12


class ArmTrajectory:
    def __init__(self, cfg: XArm7Config, q: np.ndarray, v: np.ndarray) -> None:
        self.lower, self.upper = np.asarray(cfg.joint_limit_lower), np.asarray(cfg.joint_limit_upper)
        self.otg = ruckig.Ruckig(ARM_DOF, 1 / cfg.servo_hz)
        self.input = ruckig.InputParameter(ARM_DOF)
        self.output = ruckig.OutputParameter(ARM_DOF)
        self.input.max_velocity = [cfg.max_joint_velocity_rad_per_s] * ARM_DOF
        self.input.max_acceleration = [cfg.max_joint_acceleration_rad_per_s2] * ARM_DOF
        self.input.max_jerk = [np.deg2rad(cfg.max_joint_jerk_deg_per_s3)] * ARM_DOF
        self.input.target_velocity = [0.0] * ARM_DOF
        self.set_start(q, v)

    def set_start(self, q: np.ndarray, v: np.ndarray) -> None:
        self.input.current_position = robot_model.arm_reference_from_feedback(q, self.lower, self.upper).tolist()
        reject_if(np.any(np.abs(v) > self.input.max_velocity[0] + 1e-08), "initial arm velocity exceeds limit")
        # 避免同位目标因停稳噪声触发 Ruckig 近零时长同步退化。
        self.input.current_velocity = np.where(np.abs(v) < 1e-12, 0.0, v).tolist()
        self.input.target_position = self.input.current_position

    def propose(self, goal: np.ndarray | None) -> np.ndarray:
        """从上一次成功发送的参考计算候选，制动可以在 SDK 准入前撤销它。"""
        # 保持请求只制动；各关节独立停稳，不继续追赶此前积累的位置目标。
        if goal is None:
            self.input.control_interface = ruckig.ControlInterface.Velocity
            self.input.synchronization = ruckig.Synchronization.No
        else:
            self.input.control_interface = ruckig.ControlInterface.Position
            self.input.synchronization = ruckig.Synchronization.Time
            self.input.target_position = goal.tolist()
        if self.otg.update(self.input, self.output) not in (ruckig.Result.Working, ruckig.Result.Finished):
            raise ValueError("Ruckig calculation failed")
        if self.output.new_calculation:
            validate_extrema(self.output.trajectory, self.input.current_position, self.lower, self.upper)
        q = robot_model.validate_arm_target(
            self.output.new_position, self.lower - _POSITION_ROUNDOFF_RAD, self.upper + _POSITION_ROUNDOFF_RAD
        )
        # 完整轨迹已通过极值检查；只归一采样点的舍入越界。
        return np.clip(q, self.lower, self.upper)

    def commit(self, q: np.ndarray) -> None:
        self.output.pass_to_input(self.input)
        self.input.current_position = q.tolist()


def _stationary_times(v, a, j) -> tuple[float, ...]:
    """求恒 jerk 段内 v(t) = v + at + jt²/2 的零点，包含恒加速度情形。"""
    if j == 0:
        return (-v / a,) if a != 0 else ()
    d = a * a - 2 * j * v
    if d < 0:
        return ()
    delta = sqrt(d)
    return ((-a - delta) / j, (-a + delta) / j)


def validate_extrema(trajectory, start, lower, upper):
    # 段端点及 v=0 处覆盖完整制动距离；库的 position_extrema 会漏掉恒加速度段内极值。
    for i, profile in enumerate(trajectory.profiles[0]):
        extrema = [start[i], *profile.p]
        for segment in (profile.brake, profile):
            # 主轨迹的 p、v、a 还包含终点。终点已纳入 extrema，不再对应新的时间段。
            for p, v, a, j, t in zip(segment.p, segment.v, segment.a, segment.j, segment.t, strict=False):
                if t == 0:
                    continue
                extrema.append(p)
                for tau in _stationary_times(v, a, j):
                    if 0 < tau < t:
                        extrema.append(p + tau * (v + tau * (a / 2 + tau * j / 6)))
        require(np.isfinite(extrema).all(), "non-finite Ruckig profile", RuntimeError)
        if min(extrema) < lower[i] - _POSITION_ROUNDOFF_RAD or max(extrema) > upper[i] + _POSITION_ROUNDOFF_RAD:
            raise robot_model.PositionLimitError(f"reference braking/position extremum outside joint {i + 1} limits")


def plan_home(cfg: XArm7Config, q: np.ndarray, v: np.ndarray, check) -> np.ndarray:
    """按伺服周期离散化，先检查连续轨迹再取样。"""
    check()
    reject_if(np.any(np.abs(v) > cfg.home_speed_rad_per_s), "HOME initial overspeed", HomePathRejected)
    planner = ArmTrajectory(cfg, q, v)
    inp = planner.input
    inp.target_position = list(cfg.home_qpos)
    inp.max_velocity = [cfg.home_speed_rad_per_s] * ARM_DOF
    inp.max_jerk = [np.deg2rad(min(cfg.max_joint_jerk_deg_per_s3, 3000))] * ARM_DOF
    inp.duration_discretization = ruckig.DurationDiscretization.Discrete
    trajectory = ruckig.Trajectory(ARM_DOF)
    result = planner.otg.calculate(inp, trajectory)
    reject_if(result not in (ruckig.Result.Working, ruckig.Result.Finished), f"Ruckig HOME {result}", RuntimeError)
    check()
    reject_if(trajectory.duration > ARM_HOME_TIMEOUT_S, "HOME trajectory exceeds motion budget", HomeTimeout)
    try:
        validate_extrema(trajectory, q, planner.lower, planner.upper)
    except robot_model.PositionLimitError as exc:
        raise HomePathRejected(str(exc)) from exc
    count = round(trajectory.duration * cfg.servo_hz)
    samples = np.array([trajectory.at_time(i / cfg.servo_hz)[0] for i in range(count + 1)])
    samples[-1] = cfg.home_qpos
    check()
    return samples
