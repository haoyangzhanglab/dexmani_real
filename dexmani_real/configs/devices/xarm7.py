"""xArm7 连接、运动限位、伺服与回零参数。"""

from dataclasses import dataclass
from math import pi, radians

import numpy as np

from dexmani_real.configs.validation import require_positive, require_positive_floats
from dexmani_real.kinematics import robot_model
from dexmani_real.utils.timing import sampling_period_ns

# 回位可能跨越大部分关节范围，沿用独立的上限，不能随伺服配置一起放宽。
_HOME_JERK_LIMIT_RAD_PER_S3 = radians(3000.0)


@dataclass(frozen=True)
class HomingConfig:
    max_speed_deg_s: float


@dataclass(frozen=True, kw_only=True)
class XArm7Config:
    ip: str
    tcp_load_mass_kg: float
    tcp_load_cog_mm: tuple[float, float, float]

    # J1–J7，位置和关节范围均使用 rad；运行范围只能在本设备有效限位内收窄。
    home_qpos: tuple[float, ...]
    joint_limit_lower: tuple[float, ...] = robot_model.XARM7_HARD_LOWER
    joint_limit_upper: tuple[float, ...] = robot_model.XARM7_HARD_UPPER

    # 未标定时只记录跟踪偏差，显式限值同时约束前次目标和候选目标。
    max_tracking_error_deg: float | None
    max_joint_velocity_deg_per_s: float
    max_joint_acceleration_deg_per_s2: float
    max_joint_jerk_deg_per_s3: float

    servo_hz: float
    feedback_hz: float
    # 主机 SDK 查询起点的时效预算；默认覆盖 25 Hz 反馈的四个周期。
    feedback_max_age_s: float

    # HOME、伺服准备与相机标定共用的实测停稳阈值。
    standstill_position_tolerance_rad: float
    standstill_velocity_tolerance_rad_s: float

    homing: HomingConfig

    def __post_init__(self):
        for name in ("home_qpos", "tcp_load_cog_mm", "joint_limit_lower", "joint_limit_upper"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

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

    @property
    def home_jerk_rad_per_s3(self) -> float:
        return min(self.max_joint_jerk_rad_per_s3, _HOME_JERK_LIMIT_RAD_PER_S3)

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
        require_positive_floats(self, allow_zero=("tcp_load_mass_kg",))
        if self.max_tracking_error_deg is not None:
            require_positive(self, "max_tracking_error_deg")
        sampling_period_ns(self.servo_hz, name="arm.servo_hz")
        if sampling_period_ns(self.feedback_hz, name="arm.feedback_hz") >= int(self.feedback_max_age_s * 1e9):
            raise ValueError("feedback period must fit freshness budget")
        if not 0.0001 <= self.max_joint_velocity_rad_per_s <= pi:
            raise ValueError("max_joint_velocity_deg_per_s must convert to [0.0001, π] rad/s")
        if not 0.01 <= self.max_joint_acceleration_rad_per_s2 <= 20.0:
            raise ValueError("max_joint_acceleration_deg_per_s2 must convert to [0.01, 20] rad/s²")
        cog = np.asarray(self.tcp_load_cog_mm, dtype=np.float64)
        if cog.shape != (3,) or not np.isfinite(cog).all():
            raise ValueError("tcp_load_cog_mm must be a finite (3,) vector")

        require_positive(self.homing, "max_speed_deg_s")
        if radians(self.homing.max_speed_deg_s) < 0.0001:
            raise ValueError("homing.max_speed_deg_s must convert to at least 0.0001 rad/s")
        robot_model.validate_arm_target(self.home_qpos, self.joint_limit_lower, self.joint_limit_upper)
