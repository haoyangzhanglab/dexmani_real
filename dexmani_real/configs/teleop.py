"""遥操作与手部重定向参数；不导入优化器或设备后端。"""

from dataclasses import dataclass
from math import inf, isfinite

from dexmani_real.configs.validation import require_integers, require_positive
from dexmani_real.utils.timing import sampling_clock_ns


def _control_period_ns(control_hz: float, target_max_age_s: float) -> int:
    period_ns = sampling_clock_ns(control_hz)
    if not isfinite(target_max_age_s) or period_ns >= int(target_max_age_s * 1e9):
        raise ValueError("target_max_age_s must be finite and longer than the control period")
    return period_ns


@dataclass(frozen=True)
class TeleopConfig:
    control_hz: float = 16.0
    # 每控制步中新目标的权重：0 保留参考，1 直接跟随新目标。
    ema_alpha_pos: float = 0.8
    ema_alpha_rot: float = 0.5
    vr_pos_scale: float = 0.7
    # 腕部与手部中最早接收的分量决定整帧的时效。
    vr_stale_threshold_s: float = 0.5
    # 命令目标租约，与来源观测 TTL 独立。
    target_max_age_s: float = 0.25
    vr_max_wrist_speed_m_s: float = 1.4
    vr_max_wrist_angular_speed_deg_s: float = 650.0

    def validate(self) -> int:
        """校验 VR 控制参数并返回实际调度周期（ns）。"""
        if not (0.0 <= self.ema_alpha_pos <= 1.0 and 0.0 <= self.ema_alpha_rot <= 1.0):
            raise ValueError("EMA alphas must be in [0, 1]")
        require_positive(
            self, "vr_pos_scale", "vr_stale_threshold_s", "vr_max_wrist_speed_m_s", "vr_max_wrist_angular_speed_deg_s"
        )
        return _control_period_ns(self.control_hz, self.target_max_age_s)


@dataclass(frozen=True)
class JogConfig:
    control_hz: float = 30.0
    # 点动及 braking/hold 目标每个控制步续租。
    target_max_age_s: float = 0.25
    delta_pos_m: float = 0.008
    delta_rpy_rad: float = 0.03
    workspace_command_margin_m: float = 0.005

    def validate(self) -> int:
        require_positive(self, "delta_pos_m", "delta_rpy_rad")
        if not 0 <= self.workspace_command_margin_m < inf:
            raise ValueError("workspace_command_margin_m must be finite and non-negative")
        return _control_period_ns(self.control_hz, self.target_max_age_s)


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
    landmark_filter: str = "none"
    landmark_filter_min_cutoff_hz: float = 1.0
    landmark_filter_beta: float = 0.05
    landmark_filter_derivative_cutoff_hz: float = 1.0

    def validate(self) -> None:
        if type(self.use_geometry_seed) is not bool:
            raise ValueError("hand_retargeting.use_geometry_seed must be a boolean")
        if self.landmark_filter not in ("none", "one_euro"):
            raise ValueError("hand_retargeting.landmark_filter must be 'none' or 'one_euro'")
        require_integers(self, "calibration_samples", "max_evaluations", minimum=2)
        if not (0 < self.calibration_max_relative_mad < 1 and 0 < self.bone_length_tolerance < 1):
            raise ValueError("calibration_max_relative_mad and bone_length_tolerance must be in (0, 1)")
        require_positive(self, "calibration_timeout_s", "huber_delta_m", "max_joint_speed_rad_s", "max_solve_time_s")
        if not 0 < self.pinch_full_m < self.pinch_start_m < inf:
            raise ValueError("pinch distances must satisfy 0 < full < start")
        # 关闭滤波时这些参数也会随实验配置写入 Raw。
        require_positive(self, "landmark_filter_min_cutoff_hz", "landmark_filter_derivative_cutoff_hz")
        for name in ("damping_s", "smoothing_tau_s", "direction_scale_m", "landmark_filter_beta"):
            if not 0 <= getattr(self, name) < inf:
                raise ValueError(f"hand_retargeting.{name} must be finite and non-negative")


DEFAULT_TASK_NAME = "test"
