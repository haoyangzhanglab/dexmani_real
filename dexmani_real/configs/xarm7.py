"""xArm7 连接、运动限位、伺服与回零参数。"""

from dataclasses import dataclass
from math import pi, radians

import numpy as np

from dexmani_real.configs.validation import require_nonnegative, require_positive
from dexmani_real.geometry import robot_model
from dexmani_real.utils.timing import sampling_clock_ns


@dataclass(frozen=True)
class HomingConfig:
    max_speed_deg_s: float = 45.0
    collision_margin_m: float = 0.02


@dataclass(frozen=True)
class ArmConfig:
    ip: str = "192.168.1.111"
    collision_sensitivity: int | None = None  # None 保留控制器设置，显式 0 关闭碰撞检测。
    tcp_load_mass_kg: float = 1.1
    tcp_load_cog_mm: tuple[float, float, float] = (16.3, 7.9, 109.5)

    # J1–J7，位置和关节范围均使用 rad；运行范围只能在本设备有效限位内收窄。
    home_qpos: tuple[float, ...] = (0.0, 0.041888, 0.001745, 0.417134, -3.138102, 1.195551, 0.0)
    joint_limit_lower: tuple[float, ...] = robot_model.XARM7_HARD_LOWER
    joint_limit_upper: tuple[float, ...] = robot_model.XARM7_HARD_UPPER

    max_joint_velocity_deg_per_s: float = 180.0
    max_joint_acceleration_deg_per_s2: float = 1100.0
    max_joint_jerk_deg_per_s3: float = 12000.0

    servo_hz: float = 100.0
    feedback_hz: float = 25.0
    # 主机 SDK 查询起点的时效预算；默认覆盖 25 Hz 反馈的四个周期。
    feedback_max_age_s: float = 4 / 25

    # HOME、伺服准备与相机标定共用的实测停稳阈值。
    standstill_position_tolerance_rad: float = 0.002618
    standstill_velocity_tolerance_rad_s: float = 0.03

    homing: HomingConfig = HomingConfig()

    @property
    def max_joint_velocity_rad_per_s(self) -> float:
        return radians(self.max_joint_velocity_deg_per_s)

    @property
    def max_joint_acceleration_rad_per_s2(self) -> float:
        return radians(self.max_joint_acceleration_deg_per_s2)

    @property
    def max_joint_jerk_rad_per_s3(self) -> float:
        return radians(self.max_joint_jerk_deg_per_s3)

    @property
    def home_speed_rad_per_s(self) -> float:
        return min(radians(self.homing.max_speed_deg_s), self.max_joint_velocity_rad_per_s)

    def within_standstill_speed(self, qvel: np.ndarray) -> bool:
        """单帧速度阈值。停稳还要核对连续反馈和位置漂移。"""
        return bool(np.max(np.abs(qvel)) <= self.standstill_velocity_tolerance_rad_s)

    def validate(self) -> None:
        robot_model.validate_joint_limits(
            "arm joint limits",
            (self.joint_limit_lower, self.joint_limit_upper),
            (robot_model.XARM7_HARD_LOWER, robot_model.XARM7_HARD_UPPER),
        )
        if not isinstance(self.ip, str) or not self.ip.strip():
            raise ValueError("arm ip must be non-empty")
        sensitivity = self.collision_sensitivity
        if sensitivity is not None and (type(sensitivity) is not int or not 0 <= sensitivity <= 5):
            raise ValueError("arm collision_sensitivity must be None or an integer in [0, 5]")
        require_positive(
            self,
            "feedback_max_age_s",
            "max_joint_velocity_deg_per_s",
            "max_joint_acceleration_deg_per_s2",
            "max_joint_jerk_deg_per_s3",
            "standstill_position_tolerance_rad",
            "standstill_velocity_tolerance_rad_s",
        )
        sampling_clock_ns(self.servo_hz)
        if sampling_clock_ns(self.feedback_hz) >= int(self.feedback_max_age_s * 1e9):
            raise ValueError("feedback period must fit freshness budget")
        if not 0.0001 <= self.max_joint_velocity_rad_per_s <= pi:
            raise ValueError("max_joint_velocity_deg_per_s must convert to [0.0001, π] rad/s")
        if not 0.01 <= self.max_joint_acceleration_rad_per_s2 <= 20.0:
            raise ValueError("max_joint_acceleration_deg_per_s2 must convert to [0.01, 20] rad/s²")
        require_nonnegative(self, "tcp_load_mass_kg")
        cog = np.asarray(self.tcp_load_cog_mm, dtype=np.float64)
        if cog.shape != (3,) or not np.isfinite(cog).all():
            raise ValueError("tcp_load_cog_mm must be a finite (3,) vector")

        require_positive(self.homing, "max_speed_deg_s", "collision_margin_m")
        if radians(self.homing.max_speed_deg_s) < 0.0001:
            raise ValueError("homing.max_speed_deg_s must convert to at least 0.0001 rad/s")
        robot_model.validate_arm_target(self.home_qpos, self.joint_limit_lower, self.joint_limit_upper)
