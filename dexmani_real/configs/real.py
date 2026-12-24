from math import degrees, radians
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import yaml
from pydantic import AfterValidator, Field, StrictBool, StrictFloat, StrictInt
from pydantic.dataclasses import dataclass

from dexmani_real.configs import RULES, Count, Index, Name, Nonnegative, Positive
from dexmani_real.kinematics import robot_model
from dexmani_real.paths import PRESET_DIR, PROJECT_DIR
from dexmani_real.utils import reject_if, require, sampling_period_ns


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # 同一参数写两次通常是合并实验配置时的笔误，不能静默改变控制行为。
        values = super().construct_mapping(node, deep=deep)
        if len(values) != len(node.value) or not all(isinstance(k, str) for k in values):
            raise ValueError(f"expected unique string keys near line {node.start_mark.line + 1}")
        return values


def read_yaml(path: Path) -> dict:
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    require(isinstance(data, dict), f"{path}: expected a YAML mapping", TypeError)
    return data


ArmPose = Annotated[tuple[StrictFloat, ...], Field(min_length=7, max_length=7)]
HandPose = Annotated[tuple[StrictFloat, ...], Field(min_length=12, max_length=12)]
MAX_COMMAND_HZ = 83
FEEDBACK_HZ = 30
FEEDBACK_PERIOD_NS = round(1e9 / FEEDBACK_HZ)
XYZRGB_DIM = 6
HOI_NUM_POINTS = 1024
HOI_POINT_SHAPE = (HOI_NUM_POINTS, 3)


@dataclass(config=RULES, frozen=True, kw_only=True)
class XArm7Config:
    ip: Name
    tcp_load_mass_kg: Nonnegative
    tcp_load_cog_mm: tuple[StrictFloat, StrictFloat, StrictFloat]
    home_qpos: ArmPose
    joint_limit_lower: ArmPose = robot_model.XARM7_HARD_LOWER
    joint_limit_upper: ArmPose = robot_model.XARM7_HARD_UPPER
    max_tracking_error_deg: Positive | None
    max_joint_velocity_deg_per_s: Annotated[Positive, Field(le=180)]
    max_joint_acceleration_deg_per_s2: Positive
    max_joint_jerk_deg_per_s3: Positive
    servo_hz: Positive
    feedback_hz: Positive
    feedback_max_age_s: Positive
    standstill_position_tolerance_rad: Positive
    standstill_velocity_tolerance_rad_s: Positive
    home_speed_deg_s: Annotated[Positive, Field(ge=degrees(0.0001))]

    @property
    def max_joint_velocity_rad_per_s(self) -> float:
        return radians(self.max_joint_velocity_deg_per_s)

    @property
    def max_joint_acceleration_rad_per_s2(self) -> float:
        return radians(self.max_joint_acceleration_deg_per_s2)

    @property
    def home_speed_rad_per_s(self) -> float:
        return min(radians(self.home_speed_deg_s), self.max_joint_velocity_rad_per_s)

    def within_standstill_speed(self, qvel: np.ndarray) -> bool:
        return bool(np.max(np.abs(qvel)) <= self.standstill_velocity_tolerance_rad_s)

    def __post_init__(self):
        limits = self.joint_limit_lower, self.joint_limit_upper
        robot_model.validate_joint_limits("arm", limits, (robot_model.XARM7_HARD_LOWER, robot_model.XARM7_HARD_UPPER))
        robot_model.validate_arm_target(self.home_qpos, *limits)
        if self.max_joint_velocity_rad_per_s < 0.0001 or not 0.01 <= self.max_joint_acceleration_rad_per_s2 <= 20:
            raise ValueError("arm velocity/acceleration outside limits")
        sampling_period_ns(self.servo_hz)
        reject_if(sampling_period_ns(self.feedback_hz) >= int(self.feedback_max_age_s * 1e9), "arm feedback too slow")


@dataclass(config=RULES, frozen=True, kw_only=True)
class XHandConfig:
    enabled: StrictBool
    comm_type: Literal["ethercat", "serial"]
    device_name: Name | None
    baudrate: Count
    device_id: Annotated[Index, Field(le=255)]
    home_qpos_deg: HandPose
    qpos_min_rad: HandPose
    qpos_max_rad: HandPose = robot_model.XHAND_RATED_QPOS_MAX_RAD
    kp: Annotated[tuple[Count, ...], Field(min_length=12, max_length=12)]
    ki: Index
    kd: Index
    tor_max: Annotated[tuple[Annotated[Index, Field(le=400)], ...], Field(min_length=12, max_length=12)]
    feedback_max_age_s: Positive
    submission_budget_s: Positive
    max_joint_speed_rad_s: Positive
    tactile_max_age_s: Positive
    tactile_calibration_samples: Annotated[Count, Field(ge=2)]
    tactile_calibration_interval_s: Positive
    tactile_calibration_timeout_s: Positive
    tactile_contact_limits: tuple[Positive, Positive]
    tactile_residual_limits: tuple[Positive, Positive]
    home_tolerance_deg: Positive

    def __post_init__(self):
        require(self.comm_type != "ethercat" or "/" not in (self.device_name or ""), "invalid EtherCAT interface")
        limits = self.qpos_min_rad, self.qpos_max_rad
        robot_model.validate_joint_limits("hand", limits, robot_model.XHAND_RATED_LIMITS)
        robot_model.validate_hand_target(self.home_qpos_rad, *limits)
        require(self.feedback_max_age_ns > FEEDBACK_PERIOD_NS, "invalid hand feedback age")
        require(1e-9 <= self.submission_budget_s < self.feedback_max_age_s, "invalid hand write budget")
        required = (self.tactile_calibration_samples + 1) * round(self.tactile_calibration_interval_s * 1e9)
        if self.tactile_calibration_interval_s < 1e-9 or int(self.tactile_calibration_timeout_s * 1e9) <= required:
            raise ValueError("insufficient tactile calibration time")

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


@dataclass(config=RULES, frozen=True, kw_only=True)
class CameraConfig:
    serial: Name | None
    width: Count
    height: Count
    fps: Count
    max_frame_age_s: Positive
    l515_visual_preset: Annotated[Index, Field(le=5)]
    l515_confidence_threshold: Annotated[Index, Field(le=3)] | None
    warmup_frames: Index

    @property
    def image_shape(self):
        return self.height, self.width


@dataclass(config=RULES, frozen=True, kw_only=True)
class VRConfig:
    transport: Literal["tcp_server", "tcp_client", "udp"]
    host: Annotated[Name, Field(pattern=r"^[^\s\x00]+$")]
    port: Annotated[Count, Field(le=65535)]


def _ordered_workspace(bounds):
    lower, upper = np.reshape(bounds, (2, 3))
    reject_if(np.any(lower >= upper), "workspace bounds must be ordered")
    return bounds


Workspace = Annotated[tuple[StrictFloat, ...], Field(min_length=6, max_length=6), AfterValidator(_ordered_workspace)]


@dataclass(config=RULES, frozen=True, kw_only=True)
class IKConfig:
    target_speed_deg_s: Positive
    singularity_threshold: Annotated[Positive, Field(lt=1)]
    max_joint_step_deg: Positive
    workspace_margin_m: Nonnegative
    max_tracking_error_deg: Positive
    max_rate_change_ratio: Annotated[StrictFloat, Field(gt=1, le=2)]
    position_scale_m: Positive
    posture_cost: Positive
    lm_damping: Nonnegative
    joint_margin_rad: Nonnegative
    goal_tolerance: Positive
    min_relative_progress_per_rad: Nonnegative
    joint_approach_s: Positive
    workspace_approach_s: Positive
    joint_normal_approach_s: Positive
    workspace_step_fraction: Annotated[Positive, Field(le=1)]
    workspace_tolerance_fraction: Annotated[Nonnegative, Field(le=1)]
    edge_speed_rad_s: Positive
    edge_slowdown_m: Positive


@dataclass(config=RULES, frozen=True, kw_only=True)
class LandmarkConfig:
    min_bone_m: Positive
    max_bone_m: Positive
    min_palm_span_m: Positive
    min_flexion_projection_m: Positive

    def __post_init__(self):
        reject_if(self.min_bone_m >= self.max_bone_m, "invalid bone length interval")


@dataclass(config=RULES, frozen=True, kw_only=True)
class HandRetargetingConfig:
    low_pass_cutoff_hz: Positive
    joint_margin_rad: Nonnegative
    max_evaluations: Annotated[Count, Field(ge=2)]
    max_solve_time_s: Positive
    landmarks: LandmarkConfig
    ftol_abs: Positive
    scaling: Positive
    project_dist: Positive
    escape_dist: Positive
    eta1: Positive

    def __post_init__(self):
        reject_if(self.project_dist >= self.escape_dist, "DexPilot requires project_dist < escape_dist")


@dataclass(config=RULES, frozen=True, kw_only=True)
class AnchorConfig:
    wrist_stability_m: Positive
    wrist_stability_deg: Annotated[Positive, Field(lt=180)]
    tip_stability_m: Positive
    hand_stability_deg: Annotated[Positive, Field(lt=180)]
    min_duration_s: Positive
    arm_samples: Annotated[Count, Field(ge=2)]
    hand_intervals: Count


@dataclass(config=RULES, frozen=True, kw_only=True)
class TeleopConfig:
    control_hz: Positive
    vr_pos_scale: Positive
    wrist_min_cutoff_hz: Positive
    wrist_position_beta_hz_per_m: Nonnegative
    wrist_rotation_beta_hz_per_rad: Nonnegative
    max_position_lead_m: Positive
    max_rotation_lead_deg: Annotated[Positive, Field(lt=180)]
    vr_max_pair_skew_s: Positive
    vr_stale_threshold_s: Positive
    target_max_age_s: Positive
    vr_max_wrist_speed_m_s: Positive
    vr_max_wrist_angular_speed_deg_s: Positive
    anchor: AnchorConfig

    @property
    def vr_lifetime_ns(self):
        return int(min(self.target_max_age_s, self.vr_stale_threshold_s) * 1e9)


@dataclass(config=RULES, frozen=True, kw_only=True)
class JogConfig:
    control_hz: Positive
    target_max_age_s: Positive
    delta_pos_m: Positive
    delta_rpy_rad: Positive


@dataclass(config=RULES, frozen=True, kw_only=True)
class RunConfig:
    num_episodes: Count
    max_duration_s: Positive | Literal["none"]
    seed: StrictInt
    inference_steps: Count | None
    device: Name


@dataclass(config=RULES, frozen=True, kw_only=True)
class ReplayConfig:
    max_start_error_deg: Annotated[Positive, Field(le=10)]
    endpoint_dwell_s: Positive


@dataclass(config=RULES, frozen=True, kw_only=True)
class ExecutionConfig:
    control_dt_s: Annotated[Positive, Field(ge=1e-9)] | None
    action_steps: Count | None
    mode: Literal["sync", "async", "rtc"]
    prefetch_steps: Count | None
    rtc_guidance_cap: Nonnegative | None
    max_prediction_age_s: Positive
    policy_stall_timeout_s: Positive
    hoi_max_age_s: Positive
    hoi_start_timeout_s: Positive

    def __post_init__(self):
        if self.mode != "rtc":
            require((self.mode == "async") == (self.prefetch_steps is not None), "incompatible prefetch_steps")
            require(self.rtc_guidance_cap is None, "rtc_guidance_cap requires rtc")
        if self.policy_stall_timeout_s <= self.max_prediction_age_s:
            raise ValueError("policy_stall_timeout_s must exceed max_prediction_age_s")

    @property
    def control_hz(self):
        assert self.control_dt_s is not None
        return 1 / self.control_dt_s


@dataclass(config=RULES, frozen=True, kw_only=True)
class TemplateSamplingConfig:
    seed: Index
    candidates_per_point: Annotated[Count, Field(ge=2)]
    hand_min_area_m2: Nonnegative


@dataclass(config=RULES, frozen=True, kw_only=True)
class PointCloudFilter:
    depth_range_m: tuple[Positive, Positive]
    edge_jump_m: Positive
    edge_surface_band_m: Positive
    depth_min_support: Annotated[Count, Field(le=8)]
    edge_min_support: Annotated[Count, Field(le=8)]
    voxel_size_m: Positive
    outlier_radius_m: Positive
    outlier_min_neighbors: Count

    def __post_init__(self):
        reject_if(self.depth_range_m[0] >= self.depth_range_m[1], "invalid depth range")


@dataclass(config=RULES, frozen=True, kw_only=True)
class PointCloudConfig:
    remove_table: StrictBool
    num_points: Count
    table_margin_m: Nonnegative | None
    workspace: Workspace
    min_component_points: Annotated[Count, Field(ge=2)] | None
    filter: PointCloudFilter

    def __post_init__(self):
        require(not self.remove_table or self.table_margin_m is not None, "missing table margin")


@dataclass(config=RULES, frozen=True, kw_only=True)
class HandEyeConfig:
    marker_id: Annotated[Index, Field(lt=50)]
    marker_size_m: Positive
    capture_frames: Count
    frame_timeout_s: Positive
    min_detected_frames: Annotated[Count, Field(ge=2)]
    max_reprojection_rms_px: Positive
    max_position_spread_m: Positive
    max_rotation_spread_deg: Positive
    min_samples: Annotated[Count, Field(ge=4)]
    min_rotation_deg: Annotated[Positive, Field(lt=180)]
    min_axis_separation_deg: Annotated[Positive, Field(le=90)]
    max_position_rms_mm: Positive
    max_rotation_rms_deg: Positive

    def __post_init__(self):
        reject_if(self.min_detected_frames > self.capture_frames, "too few frames for marker detection")


@dataclass(config=RULES, frozen=True, kw_only=True)
class TablePlaneConfig:
    capture_frames: Count
    inlier_distance_m: Positive
    max_tilt_deg: Annotated[Positive, Field(lt=90)]
    min_inlier_points: Annotated[Count, Field(ge=3)]
    min_inlier_ratio: Annotated[Positive, Field(le=1)]
    max_points_per_frame: Annotated[Count, Field(ge=3)]
    max_evaluated_points: Annotated[Count, Field(ge=3)]
    ransac_trials: Count
    refinement_steps: Count
    seed: Index

    def __post_init__(self):
        if self.min_inlier_points > min(self.max_evaluated_points, self.capture_frames * self.max_points_per_frame):
            raise ValueError("not enough points for plane")


@dataclass(config=RULES, frozen=True, kw_only=True)
class VRHeadingConfig:
    prepare_s: Positive
    tracking_timeout_s: Positive
    duration_s: Positive
    min_samples: Annotated[Count, Field(ge=2)]
    outlier_sigma: Positive
    max_std_deg: Positive


@dataclass(config=RULES, frozen=True, kw_only=True)
class CalibrationConfig:
    hand_eye: HandEyeConfig
    table_plane: TablePlaneConfig
    vr_heading: VRHeadingConfig


@dataclass(config=RULES, frozen=True, kw_only=True)
class EnvironmentConfig:
    workspace: Workspace
    eef_workspace_tolerance_m: Nonnegative
    calibration_dir: Name
    hand_template_dir: Name | None

    @property
    def calibration_root(self) -> Path:
        return (PROJECT_DIR / Path(self.calibration_dir).expanduser()).resolve()

    @property
    def eef_bounds(self):
        return np.reshape(self.workspace, (2, 3)).T


@dataclass(config=RULES, frozen=True, kw_only=True)
class RealConfig:
    execution: ExecutionConfig
    arm: XArm7Config
    hand: XHandConfig
    teleop: TeleopConfig
    jog: JogConfig
    vr: VRConfig
    camera: CameraConfig
    pointcloud: PointCloudConfig
    hand_num_points: Count
    hand_retargeting: HandRetargetingConfig
    environment: EnvironmentConfig
    hoi_tracking: Any = None
    hoi_repair_window_s: Positive
    ik: IKConfig
    run: RunConfig
    replay: ReplayConfig
    calibration: CalibrationConfig
    template_sampling: TemplateSamplingConfig

    def control_period_ns(self, hz: float) -> int:
        period = sampling_period_ns(hz)
        if self.hand.enabled:
            require(hz <= MAX_COMMAND_HZ, f"XHand rate must be in (0,{MAX_COMMAND_HZ}] Hz")
            require(period > self.hand.submission_budget_ns, "hand submission budget must fit one control period")
            require(period >= sampling_period_ns(self.arm.servo_hz), "arm.servo_hz below joint control frequency")
        return period

    def load_pointcloud_plane(self) -> tuple[float, float, float, float] | None:
        if not self.pointcloud.remove_table:
            return None
        from dexmani_real.geometry.calibration import load_table_plane

        return load_table_plane(self.environment.calibration_root / "table_plane.json")


def _merge(base, updates):
    for key, value in updates.items():
        if isinstance(base.get(key), dict) and isinstance(value, dict):
            _merge(base[key], value)
        else:
            base[key] = value


def load_config(path: str | Path | None = None) -> RealConfig:
    settings = read_yaml(PRESET_DIR / "defaults.yaml") | read_yaml(PRESET_DIR / "devices.yaml")
    if path is not None:
        _merge(settings, read_yaml(Path(path).expanduser()))
    execution = settings["execution"]
    if isinstance(execution, dict) and execution.get("mode") == "rtc":
        rtc = read_yaml(PRESET_DIR / "rtc.yaml")["execution"]
        for key in ("prefetch_steps", "rtc_guidance_cap"):
            if execution.get(key) is None:
                execution[key] = rtc[key]
    if settings.get("hoi_tracking") is not None:
        from cordvip_geometry import TrackingConfig

        settings["hoi_tracking"] = TrackingConfig(**settings["hoi_tracking"])
    return RealConfig(**settings)
