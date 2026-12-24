"""标定采样量和质量门限。与每台设备实测的外参、桌面平面分开保存。"""

from dataclasses import dataclass

from dexmani_real.configs.io import DEFAULTS
from dexmani_real.configs.validation import require_integers, require_positive_floats


@dataclass(frozen=True)
class HandEyeConfig:
    marker_id: int
    marker_size_m: float
    capture_frames: int
    frame_timeout_s: float
    min_detected_frames: int
    max_reprojection_rms_px: float
    max_position_spread_m: float
    max_rotation_spread_deg: float
    min_samples: int
    min_rotation_deg: float
    min_axis_separation_deg: float
    max_position_rms_mm: float
    max_rotation_rms_deg: float

    def __post_init__(self):
        require_positive_floats(self)
        require_integers(self, "marker_id", minimum=0)
        require_integers(self, "capture_frames", "min_detected_frames", minimum=2)
        # 留一验证中剩余的位姿也必须能构成两组独立的相对旋转。
        require_integers(self, "min_samples", minimum=4)
        if self.marker_id >= 50 or self.min_detected_frames > self.capture_frames:
            raise ValueError("expected a 7x7_50 marker and enough frames for detection")
        if self.min_rotation_deg >= 180 or self.min_axis_separation_deg > 90:
            raise ValueError("hand-eye rotation requirements cannot be satisfied")


@dataclass(frozen=True)
class TablePlaneConfig:
    capture_frames: int
    inlier_distance_m: float
    max_tilt_deg: float
    min_inlier_points: int
    min_inlier_ratio: float
    max_points_per_frame: int
    max_evaluated_points: int
    ransac_trials: int
    refinement_steps: int
    seed: int

    def __post_init__(self):
        require_positive_floats(self)
        require_integers(self, "capture_frames", "ransac_trials", "refinement_steps", minimum=1)
        require_integers(self, "min_inlier_points", "max_points_per_frame", "max_evaluated_points", minimum=3)
        require_integers(self, "seed", minimum=0)
        if self.max_tilt_deg >= 90 or self.min_inlier_ratio > 1:
            raise ValueError("expected a table tilt below 90 degrees and inlier ratio at most 1")
        if self.min_inlier_points > min(self.max_evaluated_points, self.capture_frames * self.max_points_per_frame):
            raise ValueError("table calibration cannot reach min_inlier_points")


@dataclass(frozen=True)
class VRHeadingConfig:
    prepare_s: float
    tracking_timeout_s: float
    duration_s: float
    min_samples: int
    outlier_sigma: float
    max_std_deg: float

    def __post_init__(self):
        require_positive_floats(self)
        require_integers(self, "min_samples", minimum=2)


@dataclass(frozen=True)
class CalibrationConfig:
    hand_eye: HandEyeConfig
    table_plane: TablePlaneConfig
    vr_heading: VRHeadingConfig


_CALIBRATION = DEFAULTS["calibration"]
DEFAULT_CALIBRATION = CalibrationConfig(
    hand_eye=HandEyeConfig(**_CALIBRATION["hand_eye"]),
    table_plane=TablePlaneConfig(**_CALIBRATION["table_plane"]),
    vr_heading=VRHeadingConfig(**_CALIBRATION["vr_heading"]),
)
