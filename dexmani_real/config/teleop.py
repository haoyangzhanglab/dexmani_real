"""遥操作与手部重定向参数；不导入优化器或设备后端。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dexmani_real.utils.timing import sampling_clock_ns


@dataclass(frozen=True)
class TeleopConfig:
    control_hz: float = 16.0
    # 每控制步中新目标的权重：0 保留参考，1 直接跟随新目标。
    ema_alpha_pos: float = 0.8
    ema_alpha_rot: float = 0.5
    vr_pos_scale: float = 0.7
    # 最老分量的接收年龄上限，也用作整手数值重复的提示时长。
    vr_stale_threshold_s: float = 0.5
    # 命令目标租约，与来源观测 TTL 独立。
    target_max_age_s: float = 0.25
    vr_max_wrist_speed_m_s: float = 1.4
    vr_max_wrist_angular_speed_deg_s: float = 650.0

    def validate(self) -> int:
        """校验 VR 控制参数并返回实际调度周期（ns）。"""
        if not (0.0 <= self.ema_alpha_pos <= 1.0 and 0.0 <= self.ema_alpha_rot <= 1.0):
            raise ValueError("EMA alphas must be in [0, 1]")
        for name in (
            "vr_pos_scale", "vr_stale_threshold_s", "target_max_age_s",
            "vr_max_wrist_speed_m_s", "vr_max_wrist_angular_speed_deg_s",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"teleop.{name} must be finite and positive")
        period_ns = sampling_clock_ns(self.control_hz)
        if period_ns >= int(self.target_max_age_s * 1e9):
            raise ValueError("VR control period must be shorter than teleop.target_max_age_s")
        return period_ns


@dataclass(frozen=True)
class KeyboardTeleopConfig:
    control_hz: float = 30.0
    # 点动及 braking/hold 目标每个控制步续租。
    target_max_age_s: float = 0.25
    delta_pos_m: float = 0.008
    delta_rpy_rad: float = 0.03
    workspace_command_margin_m: float = 0.005

    def validate(self) -> None:
        for name in ("target_max_age_s", "delta_pos_m", "delta_rpy_rad"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"keyboard {name} must be finite and positive")
        margin = self.workspace_command_margin_m
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("workspace_command_margin_m must be finite and non-negative")


@dataclass(frozen=True)
class HandRetargetingConfig:
    """XHand DexPilot 的标定和求解参数，单位为米、弧度、秒。"""

    calibration_samples: int = 25
    calibration_timeout_s: float = 5.0
    calibration_max_relative_mad: float = 0.10
    bone_length_tolerance: float = 0.35
    huber_delta_m: float = 0.02
    pinch_start_m: float = 0.03
    pinch_full_m: float = 0.015
    # 正则系数按 1/dt 缩放，形成离散阻尼。
    damping_s: float = 0.002
    smoothing_tau_s: float = 0.030
    max_joint_speed_rad_s: float = 4.0
    max_evaluations: int = 50
    max_solve_time_s: float = 0.025
    use_geometry_seed: bool = True
    direction_scale_m: float = 0.005
    # Landmark filtering is opt-in to preserve historical teleoperation behavior.
    landmark_filter: str = "none"
    landmark_filter_min_cutoff_hz: float = 1.0
    landmark_filter_beta: float = 0.05
    landmark_filter_derivative_cutoff_hz: float = 1.0

    def validate(self) -> None:
        if type(self.use_geometry_seed) is not bool:
            raise ValueError("hand_retargeting.use_geometry_seed must be a boolean")
        if not isinstance(self.landmark_filter, str) or self.landmark_filter not in ("none", "one_euro"):
            raise ValueError("hand_retargeting.landmark_filter must be 'none' or 'one_euro'")
        for name in ("landmark_filter_min_cutoff_hz", "landmark_filter_derivative_cutoff_hz"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"hand_retargeting.{name} must be finite and positive")
        if not np.isfinite(self.landmark_filter_beta) or self.landmark_filter_beta < 0:
            raise ValueError("hand_retargeting.landmark_filter_beta must be finite and non-negative")
        for name in ("calibration_samples", "max_evaluations"):
            value = getattr(self, name)
            if type(value) is not int or value < 2:
                raise ValueError(f"hand_retargeting.{name} must be an integer >= 2")
        for name in ("calibration_max_relative_mad", "bone_length_tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"hand_retargeting.{name} must be finite and in (0, 1)")
        for name in (
            "calibration_timeout_s",
            "huber_delta_m", "pinch_start_m", "pinch_full_m",
            "max_joint_speed_rad_s", "max_solve_time_s",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"hand_retargeting.{name} must be finite and positive")
        for name in ("damping_s", "smoothing_tau_s", "direction_scale_m"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"hand_retargeting.{name} must be finite and non-negative")
        if self.pinch_full_m >= self.pinch_start_m:
            raise ValueError("pinch distances must satisfy 0 < full < start")


DEFAULT_TASK_NAME = "test"
