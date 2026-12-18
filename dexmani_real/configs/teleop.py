"""遥操作与手部重定向参数；不导入优化器或设备后端。"""

from dataclasses import dataclass
from math import inf

from dexmani_real.configs.validation import require_integers, require_positive
from dexmani_real.utils.timing import sampling_clock_ns

DEXROAM_SCALE = 1.2


def _control_period_ns(control_hz: float, lifetime_ns: int, hand_budget_ns: int = 0) -> int:
    period_ns = sampling_clock_ns(control_hz)
    if lifetime_ns <= period_ns + hand_budget_ns:
        raise ValueError("target lifetime must exceed the control period plus submission budget")
    return period_ns


@dataclass(frozen=True)
class TeleopConfig:
    control_hz: float = 16.0
    vr_pos_scale: float = 0.7
    # 低通截止频率随当前残差提高。斜率为零时使用固定截止频率。
    wrist_min_cutoff_hz: float = 1.25
    wrist_position_beta_hz_per_m: float = 1500.0  # 默认位置误差在 0.83 mm 内维持最低截止频率。
    wrist_rotation_beta_hz_per_rad: float = 4.0
    # 限制映射目标相对已提交关节目标 FK 的超前量，避免积攒追赶距离。
    max_position_lead_m: float = 0.06
    max_rotation_lead_deg: float = 60.0
    vr_max_pair_skew_s: float = 0.05
    # 腕部与手部中最早接收的分量决定整帧的时效。
    vr_stale_threshold_s: float = 0.5
    # 跟踪目标从较早的 VR 接收时间起算，保持目标从当前控制拍起算。
    target_max_age_s: float = 0.25
    vr_max_wrist_speed_m_s: float = 1.4
    vr_max_wrist_angular_speed_deg_s: float = 650.0

    @property
    def vr_lifetime_ns(self) -> int:
        return int(min(self.target_max_age_s, self.vr_stale_threshold_s) * 1e9)

    def validate(self, *, hand_budget_ns: int = 0) -> int:
        """校验 VR 控制参数并返回实际调度周期（ns）。"""
        for name in ("wrist_position_beta_hz_per_m", "wrist_rotation_beta_hz_per_rad"):
            if not 0 <= getattr(self, name) < inf:
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0 < self.max_rotation_lead_deg < 180:
            raise ValueError("max_rotation_lead_deg must be in (0, 180)")
        require_positive(
            self,
            "vr_pos_scale",
            "wrist_min_cutoff_hz",
            "max_position_lead_m",
            "vr_max_pair_skew_s",
            "vr_stale_threshold_s",
            "target_max_age_s",
            "vr_max_wrist_speed_m_s",
            "vr_max_wrist_angular_speed_deg_s",
        )
        return _control_period_ns(self.control_hz, self.vr_lifetime_ns, hand_budget_ns)


@dataclass(frozen=True)
class JogConfig:
    control_hz: float = 30.0
    # 点动及 braking/hold 目标每个控制步续租。
    target_max_age_s: float = 0.25
    delta_pos_m: float = 0.008
    delta_rpy_rad: float = 0.03

    def validate(self) -> int:
        require_positive(self, "delta_pos_m", "delta_rpy_rad", "target_max_age_s")
        return _control_period_ns(self.control_hz, int(self.target_max_age_s * 1e9))


@dataclass(frozen=True)
class HandRetargetingConfig:
    """DexRoam 右手向量重定向。"""

    scaling_factor: float = DEXROAM_SCALE
    normal_delta: float = 0.008
    huber_delta_m: float = 0.02
    low_pass_cutoff_hz: float = 1.8  # 16 Hz 时每次更新约一半残差。
    max_evaluations: int = 300
    max_solve_time_s: float = 0.025

    def validate(self) -> None:
        require_integers(self, "max_evaluations", minimum=2)
        require_positive(self, "scaling_factor", "huber_delta_m", "max_solve_time_s", "low_pass_cutoff_hz")
        if not 0 <= self.normal_delta < inf:
            raise ValueError("normal_delta must be finite and non-negative")


DEFAULT_TASK_NAME = "test"
