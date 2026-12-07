"""XHand 通信、关节范围、增益与回零参数。"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, radians

import numpy as np

from dexmani_real.robot.commands import validate_hand_qpos, validate_hand_target
from dexmani_real.robot.model import (
    HAND_DOF,
    XHAND_RATED_QPOS_MAX_RAD,
    XHAND_RATED_QPOS_MIN_RAD,
)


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
    home_qpos_deg: tuple[float, ...] = (
        30.0, 55.33, 20.0,  # 拇指
        0.17, 10.0, 15.0,   # 食指
        10.0, 15.0,         # 中指
        10.0, 15.0,         # 无名指
        10.0, 15.0,         # 小指
    )

    qpos_min_rad: tuple[float, ...] = (
        0.0, -0.698, radians(10.0),  # 拇指
        -0.174, 0.0, radians(5.0),   # 食指
        0.0, radians(5.0),           # 中指
        0.0, radians(5.0),           # 无名指
        0.0, radians(5.0),           # 小指
    )
    qpos_max_rad: tuple[float, ...] = XHAND_RATED_QPOS_MAX_RAD

    kp: tuple[int, ...] = (
        100, 100, 100,  # 拇指
        120, 100, 100,  # 食指
        100, 100,       # 中指
        100, 100,       # 无名指
        100, 100,       # 小指
    )
    ki: int = 0
    kd: int = 0

    # Mode 3 输出范围为 0–400，400 表示 100%，单位不是 mA。
    tor_max: tuple[int, ...] = (
        360, 300, 300,  # 拇指
        360, 300, 300,  # 食指
        300, 300,       # 中指
        300, 300,       # 无名指
        300, 300,       # 小指
    )

    # 关节及触觉各自使用主机查询时间判断时效。
    feedback_max_age_s: float = 0.20
    tactile_max_age_s: float = 0.10
    tactile_calibration_samples: int = 5
    # 复位前预检和复位后拟合/验证各使用一次采样预算。
    tactile_calibration_timeout_s: float = 1.0
    # Aggregate、Dense 的三轴范数上限，使用 SDK 原始单位，需现场核定。
    tactile_contact_limits: tuple[float, float] = (40.0, 40.0)
    tactile_residual_limits: tuple[float, float] = (5.0, 5.0)
    crc_retries: int = 1
    crc_retry_interval_s: float = 0.05
    home_tolerance_deg: float = 5.0

    def __post_init__(self) -> None:
        # SDK 参数和实验归档共用 Python 整数。NumPy 的 timedelta64 也继承 np.integer。
        def native_int(value):
            return int(value) if isinstance(value, np.integer) and value.dtype.kind in "iu" else value

        for name in ("baudrate", "device_id", "ki", "kd"):
            object.__setattr__(self, name, native_int(getattr(self, name)))
        for name in ("kp", "tor_max"):
            object.__setattr__(self, name, tuple(map(native_int, getattr(self, name))))

        if self.comm_type not in ("ethercat", "serial"):
            raise ValueError("hand comm_type must be 'ethercat' or 'serial'")
        if self.device_name is not None:
            if not isinstance(self.device_name, str) or not self.device_name.strip():
                raise ValueError("hand device_name must be a non-empty string or null")
            if self.comm_type == "ethercat" and "/" in self.device_name:
                raise ValueError(
                    "hand device_name for EtherCAT must be an interface name, not a device path; "
                    "set hand.device_name to the interface name or null for discovery"
                )
        if (
            not isinstance(self.device_id, int)
            or isinstance(self.device_id, bool)
            or not 0 <= self.device_id <= 255
        ):
            raise ValueError("hand device_id must be an integer in [0, 255]")

    def validate(self) -> None:
        from dexmani_real.geometry.kinematics import validate_xhand_urdf

        integer_fields = [("ki", 0), ("kd", 0)]
        if self.comm_type == "serial":
            integer_fields.append(("baudrate", 1))
        for name, minimum in integer_fields:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"hand {name} must be an integer >= {minimum}")
        self.validate_limits()
        validate_hand_qpos(self.home_qpos_rad)
        validate_xhand_urdf()
        if len(self.kp) != HAND_DOF or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in self.kp
        ):
            raise ValueError("hand kp must contain twelve positive integer gains")
        if len(self.tor_max) != HAND_DOF or any(
            not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 400
            for value in self.tor_max
        ):
            raise ValueError(
                "hand tor_max must contain twelve integers in [0, 400] (Mode 3 output scale)"
            )
        if not isfinite(self.feedback_max_age_s) or self.feedback_max_age_s <= 0:
            raise ValueError("hand feedback_max_age_s must be finite and positive")
        if type(self.crc_retries) is not int or not 0 <= self.crc_retries <= 2:
            raise ValueError("hand crc_retries must be an integer in [0, 2]")
        if not isfinite(self.crc_retry_interval_s) or self.crc_retry_interval_s <= 0:
            raise ValueError("hand crc_retry_interval_s must be finite and positive")

        for name in ("tactile_max_age_s", "tactile_calibration_timeout_s"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"hand {name} must be finite and positive")
        if type(self.tactile_calibration_samples) is not int or self.tactile_calibration_samples < 2:
            raise ValueError("hand tactile_calibration_samples must be an integer >= 2")
        for name in ("tactile_contact_limits", "tactile_residual_limits"):
            limits = getattr(self, name)
            if len(limits) != 2 or any(not isfinite(limit) or limit <= 0 for limit in limits):
                raise ValueError(f"hand {name} must contain two finite positive limits")

    def validate_limits(self) -> None:
        """实验范围必须包含在硬件额定范围内。"""
        bounds = np.asarray((self.qpos_min_rad, self.qpos_max_rad), dtype=np.float64)
        if bounds.shape != (2, HAND_DOF) or not np.isfinite(bounds).all():
            raise ValueError("hand command limits must each contain 12 finite values")
        lower, upper = bounds
        if np.any(lower >= upper):
            raise ValueError("hand command limits must have lower < upper")
        if np.any(lower < XHAND_RATED_QPOS_MIN_RAD) or np.any(upper > XHAND_RATED_QPOS_MAX_RAD):
            raise ValueError("hand command limits exceed the rated device envelope")

    @property
    def home_qpos_rad(self) -> np.ndarray:
        return np.deg2rad(self.home_qpos_deg)

    def validate_home(self) -> None:
        validate_hand_target(self.home_qpos_rad, self.qpos_min_rad, self.qpos_max_rad)
        if not isfinite(self.home_tolerance_deg) or self.home_tolerance_deg <= 0:
            raise ValueError("hand.home_tolerance_deg must be finite and positive")
