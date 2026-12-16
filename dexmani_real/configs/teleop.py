"""遥操作与手部重定向参数；不导入优化器或设备后端。"""

from dataclasses import dataclass
from math import inf, isfinite

from dexmani_real.configs.validation import require_integers, require_positive
from dexmani_real.utils.timing import sampling_clock_ns

DEXROAM_SCALE = 1.2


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
    """DexRoam 右手向量重定向与真机目标预算。"""

    scaling_factor: float = DEXROAM_SCALE
    normal_delta: float = 0.008
    huber_delta_m: float = 0.02
    low_pass_alpha: float = 0.5
    max_joint_speed_rad_s: float = 4.0
    max_evaluations: int = 300
    max_solve_time_s: float = 0.025

    def validate(self) -> None:
        require_integers(self, "max_evaluations", minimum=2)
        require_positive(self, "scaling_factor", "huber_delta_m", "max_joint_speed_rad_s", "max_solve_time_s")
        if not 0 <= self.normal_delta < inf or not 0 < self.low_pass_alpha <= 1:
            raise ValueError("normal_delta must be finite and non-negative and low_pass_alpha in (0, 1]")


DEFAULT_TASK_NAME = "test"
