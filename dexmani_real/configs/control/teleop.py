"""VR 跟随、重新建锚和键盘点动的控制参数。"""

from dataclasses import dataclass
from math import radians

from dexmani_real.configs.io import DEFAULTS
from dexmani_real.configs.validation import (
    require_integers,
    require_nonnegative,
    require_positive,
    require_positive_floats,
)
from dexmani_real.utils.timing import control_period_ns


def _leased_period_ns(control_hz: float, lifetime_ns: int, hand_budget_ns: int = 0, servo_hz=None) -> int:
    period_ns = control_period_ns(control_hz, hand_budget_ns, servo_hz=servo_hz)
    if lifetime_ns <= period_ns + hand_budget_ns:
        raise ValueError("target lifetime must exceed the control period plus submission budget")
    return period_ns


@dataclass(frozen=True)
class AnchorConfig:
    """停稳与重新建锚分别检查机器人反馈和人的输入。"""

    wrist_stability_m: float
    wrist_stability_deg: float
    tip_stability_m: float
    hand_stability_deg: float
    min_duration_s: float
    arm_samples: int
    hand_intervals: int

    def __post_init__(self):
        require_positive_floats(self)
        require_integers(self, "arm_samples", minimum=2)
        require_integers(self, "hand_intervals", minimum=1)
        if max(self.wrist_stability_deg, self.hand_stability_deg) >= 180:
            raise ValueError("anchor stability angles must be below 180 degrees")

    @property
    def hand_stability_rad(self) -> float:
        return radians(self.hand_stability_deg)


@dataclass(frozen=True)
class TeleopConfig:
    control_hz: float
    vr_pos_scale: float
    # 低通截止频率随当前残差提高。斜率为零时使用固定截止频率。
    wrist_min_cutoff_hz: float
    wrist_position_beta_hz_per_m: float
    wrist_rotation_beta_hz_per_rad: float
    # 限制映射目标相对已提交关节目标 FK 的超前量，避免积攒追赶距离。
    max_position_lead_m: float
    max_rotation_lead_deg: float
    vr_max_pair_skew_s: float
    # 腕部与手部中最早接收的分量决定整帧的时效。
    vr_stale_threshold_s: float
    # 跟踪目标从较早的 VR 接收时间起算，保持目标从当前控制拍起算。
    target_max_age_s: float
    vr_max_wrist_speed_m_s: float
    vr_max_wrist_angular_speed_deg_s: float

    anchor: AnchorConfig

    @property
    def vr_lifetime_ns(self) -> int:
        return int(min(self.target_max_age_s, self.vr_stale_threshold_s) * 1e9)

    def validate(self, *, hand_budget_ns: int = 0, servo_hz: float | None = None) -> int:
        """校验 VR 控制参数并返回实际调度周期（ns）。"""
        require_nonnegative(self, "wrist_position_beta_hz_per_m", "wrist_rotation_beta_hz_per_rad")
        require_positive(
            self,
            "vr_pos_scale",
            "max_rotation_lead_deg",
            "wrist_min_cutoff_hz",
            "max_position_lead_m",
            "vr_stale_threshold_s",
            "target_max_age_s",
            "vr_max_wrist_speed_m_s",
            "vr_max_wrist_angular_speed_deg_s",
        )
        if hand_budget_ns:
            require_positive(self, "vr_max_pair_skew_s")
        if self.max_rotation_lead_deg >= 180:
            raise ValueError("max_rotation_lead_deg must be in (0, 180)")
        return _leased_period_ns(self.control_hz, self.vr_lifetime_ns, hand_budget_ns, servo_hz)


@dataclass(frozen=True)
class JogConfig:
    control_hz: float
    # 点动及 braking/hold 目标每个控制步续租。
    target_max_age_s: float
    delta_pos_m: float
    delta_rpy_rad: float

    def validate(self) -> int:
        require_positive(self, "delta_pos_m", "delta_rpy_rad", "target_max_age_s")
        return _leased_period_ns(self.control_hz, int(self.target_max_age_s * 1e9))


_TELEOP = DEFAULTS["teleop"]
DEFAULT_TELEOP = TeleopConfig(**(_TELEOP | {"anchor": AnchorConfig(**_TELEOP["anchor"])}))
