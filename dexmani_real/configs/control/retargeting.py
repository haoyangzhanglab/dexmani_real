"""手部关键点、对捏和关节重定向参数。"""

from dataclasses import dataclass

from dexmani_real.configs.io import DEFAULTS
from dexmani_real.configs.validation import (
    require_integers,
    require_nonnegative,
    require_positive,
    require_positive_floats,
)


@dataclass(frozen=True)
class LandmarkConfig:
    min_bone_m: float
    max_bone_m: float
    min_palm_span_m: float
    min_flexion_projection_m: float

    def __post_init__(self):
        require_positive_floats(self)
        if self.min_bone_m >= self.max_bone_m:
            raise ValueError("min_bone_m must be below max_bone_m")


@dataclass(frozen=True)
class PinchConfig:
    """对捏开度的过渡区和近接触时的方向约束。"""

    full_m: float
    release_m: float
    min_m: float
    softness_m: float
    lateral_scale: float
    direction_full_m: float
    min_opposition_projection: float
    index_side_scale_m: float

    def __post_init__(self):
        require_positive(self, "min_m", "softness_m", "index_side_scale_m", "release_m", "direction_full_m")
        require_nonnegative(self, "lateral_scale")
        if not self.min_m <= self.full_m < self.release_m:
            raise ValueError("pinch requires min <= full < release")
        if self.direction_full_m <= self.min_m or not 0 < self.min_opposition_projection <= 1:
            raise ValueError("pinch direction requires a nonempty transition and projection in (0, 1]")


@dataclass(frozen=True, kw_only=True)
class HandRetargetingConfig:
    """XHand 右手。指尖以米计，关节以弧度计。"""

    posture_scale_m_per_rad: float
    direction_weight: float
    pinch_weight: float
    normal_delta: float
    huber_delta_m: float

    low_pass_cutoff_hz: float
    motion_boost_hz: float
    pinch_boost_hz: float

    joint_margin_rad: float
    max_evaluations: int
    max_solve_time_s: float

    landmarks: LandmarkConfig
    pinch: PinchConfig
    tip_response_m: float
    gap_response_m: float
    ftol_abs: float

    def validate(self) -> None:
        require_positive_floats(
            self,
            allow_zero=(
                "normal_delta",
                "posture_scale_m_per_rad",
                "direction_weight",
                "joint_margin_rad",
                "pinch_weight",
                "motion_boost_hz",
                "pinch_boost_hz",
            ),
        )
        require_integers(self, "max_evaluations", minimum=2)


_HAND = DEFAULTS["hand_retargeting"]
DEFAULT_LANDMARKS = LandmarkConfig(**_HAND["landmarks"])
DEFAULT_RETARGETING = HandRetargetingConfig(
    **(_HAND | {"landmarks": DEFAULT_LANDMARKS, "pinch": PinchConfig(**_HAND["pinch"])})
)
