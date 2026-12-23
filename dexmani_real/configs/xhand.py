"""XHand 通信、关节范围、增益与回零参数。"""

from dataclasses import dataclass
from math import inf, radians

import numpy as np

from dexmani_real.geometry import robot_model
from dexmani_real.utils.validation import positive_number, require_integers, require_positive

TACTILE_CALIBRATION_INTERVAL_NS = 20_000_000
MAX_COMMAND_HZ = 83
MAX_CRC_RETRIES = 1
FEEDBACK_HZ = 30
FEEDBACK_PERIOD_NS = round(1e9 / FEEDBACK_HZ)


@dataclass(frozen=True)
class HandConfig:
    enabled: bool = True

    comm_type: str = "serial"
    # 串口设备路径或 EtherCAT 的 Linux 网口名（如 enp3s0）。None 时由 SDK 枚举。
    device_name: str | None = "/dev/ttyUSB0"
    baudrate: int = 3_000_000
    # list_hands_id() 返回的 SDK 手部 ID，类型为 uint8_t。
    device_id: int = 0

    # SDK 顺序：拇指 3 轴、食指 3 轴，其余每指 2 轴。
    # 显式 HOME 在操作范围内部留出余量，5° 到位误差不会跨过默认边界。
    home_qpos_deg: tuple[float, ...] | list[float] = (30.0, 55.33, 20.0, 0.17, 10.0, 15.0) + (10.0, 15.0) * 3
    qpos_min_rad: tuple[float, ...] | list[float] = (0.0, -0.698, radians(10.0), -0.174, 0.0, radians(5.0)) + (
        0.0,
        radians(5.0),
    ) * 3
    qpos_max_rad: tuple[float, ...] | list[float] = robot_model.XHAND_RATED_QPOS_MAX_RAD

    kp: tuple[int, ...] | list[int] = (100, 100, 100, 120, 100, 100) + (100, 100) * 3
    ki: int = 0
    kd: int = 0

    # Mode 3 输出范围为 0–400，400 表示 100%，单位不是 mA。
    tor_max: tuple[int, ...] | list[int] = (360, 300, 300, 360, 300, 300) + (300, 300) * 3

    # 关节及触觉各自使用主机查询时间判断时效。
    feedback_max_age_s: float = 0.20
    # 一次手部收发的预算。臂发布前另计尚未完成的读取和发送间隔。
    submission_budget_s: float = 0.015
    # 目标变化率预算，供重定向、策略与回放共用，单位 rad/s。
    max_joint_speed_rad_s: float = 4.0
    tactile_max_age_s: float = 0.10
    tactile_calibration_samples: int = 5
    # 复位前预检和复位后拟合/验证各使用一次采样预算。
    tactile_calibration_timeout_s: float = 1.0
    # Aggregate、Dense 的三轴范数上限，使用 SDK 原始单位，需现场核定。
    tactile_contact_limits: tuple[float, float] | list[float] = (40.0, 40.0)
    tactile_residual_limits: tuple[float, float] | list[float] = (5.0, 5.0)
    # 仅用于位置写入和保持时的主动查询。后台采样按原周期继续。
    crc_retries: int = MAX_CRC_RETRIES
    home_tolerance_deg: float = 5.0

    def __post_init__(self) -> None:
        # 设备选择发生在按需校验参数之前，不能让字符串决定是否启手。
        if type(self.enabled) is not bool:
            raise ValueError("hand.enabled must be a bool")
        for name in (
            "kp",
            "tor_max",
            "home_qpos_deg",
            "qpos_min_rad",
            "qpos_max_rad",
            "tactile_contact_limits",
            "tactile_residual_limits",
        ):
            if isinstance(values := getattr(self, name), list):
                object.__setattr__(self, name, tuple(values))

    def validate(self) -> None:
        if not self.enabled:
            return

        limits = self.qpos_min_rad, self.qpos_max_rad
        robot_model.validate_joint_limits("hand command limits", limits, robot_model.XHAND_RATED_LIMITS)
        robot_model.validate_hand_target(self.home_qpos_rad, *limits)

        if self.comm_type not in ("ethercat", "serial"):
            raise ValueError("hand comm_type must be 'ethercat' or 'serial'")
        if self.device_name is not None:
            if not isinstance(self.device_name, str) or not self.device_name.strip():
                raise ValueError("hand device_name must be a non-empty string or null")
            if self.comm_type == "ethercat" and "/" in self.device_name:
                raise ValueError("EtherCAT device_name must be an interface name or None for discovery")
        if type(self.device_id) is not int or not 0 <= self.device_id <= 255:
            raise ValueError("hand device_id must be an integer in [0, 255]")

        require_integers(self, "ki", "kd", minimum=0)
        if self.comm_type == "serial":
            require_integers(self, "baudrate", minimum=1)
        for name, values, low, high in (("kp", self.kp, 1, inf), ("tor_max", self.tor_max, 0, 400)):
            if (
                not isinstance(values, tuple)
                or len(values) != robot_model.HAND_DOF
                or not all(type(v) is int and low <= v <= high for v in values)
            ):
                raise ValueError(f"hand {name} requires twelve integers in [{low}, {high}]")
        require_positive(self, "feedback_max_age_s", "submission_budget_s")
        if self.feedback_max_age_ns <= FEEDBACK_PERIOD_NS:
            raise ValueError(f"{FEEDBACK_HZ} Hz feedback service must fit hand.feedback_max_age_s")
        if not 1e-9 <= self.submission_budget_s < self.feedback_max_age_s:
            raise ValueError("hand.submission_budget_s must be at least 1 ns and below feedback_max_age_s")
        if type(self.crc_retries) is not int or not 0 <= self.crc_retries <= MAX_CRC_RETRIES:
            raise ValueError(f"hand crc_retries must be in [0, {MAX_CRC_RETRIES}]")
        require_positive(self, "max_joint_speed_rad_s", "home_tolerance_deg")

    def validate_calibration(self):
        require_integers(self, "tactile_calibration_samples", minimum=2)
        require_positive(self, "tactile_max_age_s", "tactile_calibration_timeout_s")
        minimum = (self.tactile_calibration_samples + 1) * TACTILE_CALIBRATION_INTERVAL_NS
        if int(self.tactile_calibration_timeout_s * 1e9) <= minimum:
            raise ValueError(f"tactile calibration requires more than {minimum / 1e6:g} ms")
        for name in ("tactile_contact_limits", "tactile_residual_limits"):
            pair = getattr(self, name)
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(f"hand {name} must contain two limits")
            for value in pair:
                positive_number(f"hand.{name}", value)

    @property
    def submission_budget_ns(self) -> int:
        return round(self.submission_budget_s * 1e9)

    @property
    def feedback_max_age_ns(self) -> int:
        return int(self.feedback_max_age_s * 1e9)

    @property
    def hold_max_age_ns(self) -> int:
        return min(self.feedback_max_age_ns, 4 * FEEDBACK_PERIOD_NS)

    @property
    def home_qpos_rad(self) -> np.ndarray:
        return np.deg2rad(self.home_qpos_deg)
