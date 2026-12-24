"""真机配置。YAML 提供实验默认值，标量严格校验，向量在读取时冻结为 tuple。"""

from dataclasses import asdict, replace
from math import degrees, isfinite, radians
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

import numpy as np
import yaml
from pydantic import Field, StrictBool, StrictFloat, StrictInt
from pydantic.dataclasses import dataclass

from dexmani_real.configs import RULES, Count, Index, Name, Nonnegative, Positive
from dexmani_real.kinematics import robot_model
from dexmani_real.paths import PRESET_DIR
from dexmani_real.utils import require
from dexmani_real.utils.timing import sampling_period_ns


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
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a YAML mapping")
    return data


DEFAULTS = read_yaml(PRESET_DIR / "defaults.yaml")
DEVICES = read_yaml(PRESET_DIR / "devices.yaml")


HandPose = Annotated[tuple[StrictFloat, ...], Field(min_length=12, max_length=12)]
DEFAULT_TASK_NAME = "test"
MAX_COMMAND_HZ = 83
MAX_CRC_RETRIES = 1
FEEDBACK_HZ = 30
FEEDBACK_PERIOD_NS = round(1e9 / FEEDBACK_HZ)
XYZRGB_DIM = 6
HOI_NUM_POINTS = 1024
HOI_POINT_SHAPE = (HOI_NUM_POINTS, 3)
HOI_MIN_POINTS_PER_OBJECT = 64
HOI_MAX_OBJECTS = HOI_NUM_POINTS // HOI_MIN_POINTS_PER_OBJECT


@dataclass(config=RULES, frozen=True, kw_only=True)
class HomingConfig:
    max_speed_deg_s: Annotated[Positive, Field(ge=degrees(0.0001))]


@dataclass(config=RULES, frozen=True, kw_only=True)
class XArm7Config:
    ip: Name
    tcp_load_mass_kg: Nonnegative
    tcp_load_cog_mm: tuple[StrictFloat, StrictFloat, StrictFloat]
    home_qpos: tuple[StrictFloat, ...]
    joint_limit_lower: tuple[StrictFloat, ...] = robot_model.XARM7_HARD_LOWER
    joint_limit_upper: tuple[StrictFloat, ...] = robot_model.XARM7_HARD_UPPER
    max_tracking_error_deg: Positive | None
    max_joint_velocity_deg_per_s: Annotated[Positive, Field(le=180)]
    max_joint_acceleration_deg_per_s2: Positive
    max_joint_jerk_deg_per_s3: Positive
    servo_hz: Positive
    feedback_hz: Positive
    feedback_max_age_s: Positive
    standstill_position_tolerance_rad: Positive
    standstill_velocity_tolerance_rad_s: Positive
    homing: HomingConfig

    @property
    def max_joint_velocity_rad_per_s(self) -> float:
        return radians(self.max_joint_velocity_deg_per_s)

    @property
    def max_joint_acceleration_rad_per_s2(self) -> float:
        return radians(self.max_joint_acceleration_deg_per_s2)

    @property
    def max_joint_jerk_rad_per_s3(self) -> float:
        return radians(self.max_joint_jerk_deg_per_s3)

    @property
    def home_speed_rad_per_s(self) -> float:
        return min(radians(self.homing.max_speed_deg_s), self.max_joint_velocity_rad_per_s)

    @property
    def home_jerk_rad_per_s3(self) -> float:
        return min(self.max_joint_jerk_rad_per_s3, radians(3000))

    def within_standstill_speed(self, qvel: np.ndarray) -> bool:
        return bool(np.max(np.abs(qvel)) <= self.standstill_velocity_tolerance_rad_s)

    def __post_init__(self):
        limits = self.joint_limit_lower, self.joint_limit_upper
        robot_model.validate_joint_limits("arm", limits, (robot_model.XARM7_HARD_LOWER, robot_model.XARM7_HARD_UPPER))
        robot_model.validate_arm_target(self.home_qpos, *limits)
        if self.max_joint_velocity_rad_per_s < 0.0001 or not 0.01 <= self.max_joint_acceleration_rad_per_s2 <= 20:
            raise ValueError("arm velocity/acceleration outside limits")
        sampling_period_ns(self.servo_hz)
        if sampling_period_ns(self.feedback_hz) >= int(self.feedback_max_age_s * 1e9):
            raise ValueError("feedback period must fit freshness budget")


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
    crc_retries: Annotated[Index, Field(le=MAX_CRC_RETRIES)]
    home_tolerance_deg: Positive

    def __post_init__(self):
        if self.comm_type == "ethercat" and "/" in (self.device_name or ""):
            raise ValueError("invalid EtherCAT interface")
        limits = self.qpos_min_rad, self.qpos_max_rad
        robot_model.validate_joint_limits("hand", limits, robot_model.XHAND_RATED_LIMITS)
        robot_model.validate_hand_target(self.home_qpos_rad, *limits)
        if (
            self.feedback_max_age_ns <= FEEDBACK_PERIOD_NS
            or not 1e-9 <= self.submission_budget_s < self.feedback_max_age_s
        ):
            raise ValueError("invalid hand feedback / submission timing")
        required = (self.tactile_calibration_samples + 1) * self.tactile_calibration_interval_ns
        if self.tactile_calibration_interval_s < 1e-9 or int(self.tactile_calibration_timeout_s * 1e9) <= required:
            raise ValueError("insufficient tactile calibration time")

    def check_rate(self, hz: float):
        if self.enabled and not 0 < hz <= MAX_COMMAND_HZ:
            raise ValueError(f"XHand target rate must be in (0, {MAX_COMMAND_HZ}] Hz")

    @property
    def tactile_calibration_interval_ns(self) -> int:
        return round(self.tactile_calibration_interval_s * 1e9)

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
class HandCheckConfig:
    action_timeout_s: Annotated[Positive, Field(ge=1e-9)]
    dwell_s: Annotated[Positive, Field(ge=1e-9)]
    fist_qpos_deg: HandPose
    v_qpos_deg: HandPose
    ok_qpos_deg: HandPose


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


@dataclass(config=RULES, frozen=True, kw_only=True)
class WorkspaceBounds:
    x_min: StrictFloat
    x_max: StrictFloat
    y_min: StrictFloat
    y_max: StrictFloat
    z_min: StrictFloat
    z_max: StrictFloat

    def __post_init__(self):
        if not (self.x_min < self.x_max and self.y_min < self.y_max and self.z_min < self.z_max):
            raise ValueError("workspace bounds must be ordered")

    def as_array(self):
        return np.array([(self.x_min, self.x_max), (self.y_min, self.y_max), (self.z_min, self.z_max)])


@dataclass(config=RULES, frozen=True, kw_only=True)
class MotionConfig:
    ik_target_speed_deg_s: Positive
    ik_singularity_threshold: Annotated[Positive, Field(lt=1)]
    ik_max_joint_step_deg: Positive
    ik_workspace_margin_m: Nonnegative
    ik_max_tracking_error_deg: Positive
    ik_max_rate_change_ratio: Annotated[StrictFloat, Field(gt=1, le=2)]


@dataclass(config=RULES, frozen=True, kw_only=True)
class IKConfig:
    qp_solver: ClassVar[str] = "daqp"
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

    def recording_parameters(self):
        return dict(
            name="Pink", qp_solver=self.qp_solver, urdf=robot_model.XARM7_XHAND_RIGHT_URDF_PATH.name, **asdict(self)
        )


@dataclass(config=RULES, frozen=True, kw_only=True)
class LandmarkConfig:
    min_bone_m: Positive
    max_bone_m: Positive
    min_palm_span_m: Positive
    min_flexion_projection_m: Positive

    def __post_init__(self):
        if self.min_bone_m >= self.max_bone_m:
            raise ValueError("invalid bone length interval")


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
        if self.project_dist >= self.escape_dist:
            raise ValueError("DexPilot requires project_dist < escape_dist")


@dataclass(config=RULES, frozen=True, kw_only=True)
class AnchorConfig:
    wrist_stability_m: Positive
    wrist_stability_deg: Annotated[Positive, Field(lt=180)]
    tip_stability_m: Positive
    hand_stability_deg: Annotated[Positive, Field(lt=180)]
    min_duration_s: Positive
    arm_samples: Annotated[Count, Field(ge=2)]
    hand_intervals: Count

    @property
    def hand_stability_rad(self):
        return radians(self.hand_stability_deg)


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
    max_duration_s: Positive | None
    seed: StrictInt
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
        if (
            self.mode == "sync"
            and self.prefetch_steps is not None
            or self.mode == "async"
            and self.prefetch_steps is None
        ):
            raise ValueError("prefetch_steps requires async or rtc and is mandatory for async")
        if self.mode != "rtc" and self.rtc_guidance_cap is not None:
            raise ValueError("rtc_guidance_cap requires rtc")
        if self.control_dt_s is not None and not isfinite(self.control_dt_s * 1e9):
            raise ValueError("invalid control_dt_s")
        if (
            not isfinite(self.policy_stall_timeout_s * 1e9)
            or not isfinite(self.max_prediction_age_s * 1e9)
            or round(self.policy_stall_timeout_s * 1e9) <= round(self.max_prediction_age_s * 1e9)
        ):
            raise ValueError("policy_stall_timeout_s must exceed max_prediction_age_s")

    @property
    def control_hz(self):
        assert self.control_dt_s is not None
        return 1 / self.control_dt_s


RTC_PRESET = ExecutionConfig(**(DEFAULTS["execution"] | read_yaml(PRESET_DIR / "rtc.yaml")["execution"]))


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
        if self.depth_range_m[0] >= self.depth_range_m[1]:
            raise ValueError("invalid depth range")


@dataclass(config=RULES, frozen=True, kw_only=True)
class PointCloudConfig:
    remove_table: StrictBool
    num_points: Count
    table_margin_m: Nonnegative | None
    workspace: Annotated[tuple[StrictFloat, ...], Field(min_length=6, max_length=6)]
    min_component_points: Annotated[Count, Field(ge=2)] | None
    filter: PointCloudFilter

    def __post_init__(self):
        if self.remove_table and self.table_margin_m is None:
            raise ValueError("missing table margin")
        lower, upper = np.reshape(self.workspace, (2, 3))
        if np.any(lower >= upper):
            raise ValueError("workspace bounds must be ordered")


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
        if self.min_detected_frames > self.capture_frames:
            raise ValueError("too few frames for marker detection")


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
    workspace: WorkspaceBounds
    eef_workspace_tolerance_m: Nonnegative
    table_plane_path: Name | None
    hand_template_dir: Name | None


@dataclass(config=RULES, frozen=True)
class RealConfig:
    execution: ExecutionConfig = ExecutionConfig(**DEFAULTS["execution"])
    arm: XArm7Config = XArm7Config(**DEVICES["arm"])
    hand: XHandConfig = XHandConfig(**DEVICES["hand"])
    motion: MotionConfig = MotionConfig(**DEFAULTS["motion"])
    teleop: TeleopConfig = TeleopConfig(**DEFAULTS["teleop"])
    jog: JogConfig = JogConfig(**DEFAULTS["jog"])
    vr: VRConfig = VRConfig(**DEVICES["vr"])
    camera: CameraConfig = CameraConfig(**DEVICES["camera"])
    pointcloud: PointCloudConfig = PointCloudConfig(**DEFAULTS["pointcloud"])
    hand_num_points: Count = DEFAULTS["hand_num_points"]
    hand_retargeting: HandRetargetingConfig = HandRetargetingConfig(**DEFAULTS["hand_retargeting"])
    environment: EnvironmentConfig = EnvironmentConfig(**DEFAULTS["environment"])
    # 只在使用物体跟踪时加载可选后端。None 使用该后端的默认设置。
    hoi_tracking: Any = None
    hoi_repair_window_s: Positive = DEFAULTS["hoi_repair_window_s"]
    ik: IKConfig = IKConfig(**DEFAULTS["ik"])
    run: RunConfig = RunConfig(**DEFAULTS["run"])
    replay: ReplayConfig = ReplayConfig(**DEFAULTS["replay"])
    calibration: CalibrationConfig = CalibrationConfig(**DEFAULTS["calibration"])
    template_sampling: TemplateSamplingConfig = TemplateSamplingConfig(**DEFAULTS["template_sampling"])
    hand_check: HandCheckConfig = HandCheckConfig(**DEFAULTS["hand_check"])

    def load_pointcloud_plane(self) -> tuple[float, float, float, float] | None:
        if not self.pointcloud.remove_table:
            return None
        from dexmani_real.geometry.calibration import load_table_plane

        return load_table_plane(self.environment.table_plane_path)


def _merge(base, updates):
    result = base.copy()
    for key, value in updates.items():
        result[key] = (
            _merge(result[key], value) if isinstance(result.get(key), dict) and isinstance(value, dict) else value
        )
    return result


def load_config(path: str | Path | None = None) -> RealConfig:
    if path is None:
        return RealConfig()
    path = Path(path).expanduser()
    require(path.suffix in (".yaml", ".yml"), "expected YAML experiment")
    data = _merge(DEFAULTS | DEVICES, read_yaml(path))
    if isinstance(data["run"], dict) and data["run"]["max_duration_s"] is None:
        raise ValueError("run.max_duration_s in YAML cannot be null")
    if data.get("hoi_tracking") is not None:
        from cordvip_geometry import TrackingConfig

        opts = data["hoi_tracking"]
        require(isinstance(opts, dict), "hoi_tracking must be a mapping")
        data["hoi_tracking"] = TrackingConfig(**opts)
    return RealConfig(**data)


def load_session_config(options: dict) -> RealConfig:
    runtime = load_config(options.pop("config"))
    # argparse.SUPPRESS 使显式的 seed=0 和不限时与未传参数可区分。
    run = {key: options.pop(key) for key in vars(runtime.run) if key in options}
    if run:
        runtime = replace(runtime, run=replace(runtime.run, **run))
    if "action_steps" in options:
        runtime = replace(runtime, execution=replace(runtime.execution, action_steps=options.pop("action_steps")))
    return runtime
