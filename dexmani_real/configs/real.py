from math import degrees, radians
from pathlib import Path
from typing import Annotated, Any, Literal
import numpy as np
import yaml
from mergedeep import merge
from pydantic import AfterValidator, BaseModel, Field, StrictBool, StrictFloat, StrictInt
from dexmani_real.configs import RULES, Count, Index, Name, Nonnegative, Positive
from dexmani_real.kinematics import robot_model
from dexmani_real.paths import PRESET_DIR, PROJECT_DIR
from dexmani_real.utils import reject_if, require, sampling_period_ns

class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # YAML 默认会静默覆盖重复键，可能改变控制参数。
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

MAX_COMMAND_HZ, FEEDBACK_HZ = 83, 30
FEEDBACK_PERIOD_NS = round(1e9 / FEEDBACK_HZ)
FEEDBACK_CAPACITY = 64  # 臂、手各自的反馈环，最多一半用于回看，其余留给并发采样和录制。

XYZRGB_DIM = 6
HOI_NUM_POINTS = 1024
HOI_POINT_SHAPE = (HOI_NUM_POINTS, 3)

class Config(BaseModel):
    model_config = {**RULES, "frozen": True}

    def updated(self, **changes):
        """更新运行参数时重新执行所有设备约束。"""
        return type(self)(**(vars(self) | changes))

class XArm7Config(Config):
    ip: Name
    tcp_load_mass_kg: Nonnegative
    tcp_load_cog_mm: tuple[StrictFloat, StrictFloat, StrictFloat]

    home_qpos: ArmPose
    joint_limit_lower: ArmPose = robot_model.XARM7_HARD_LOWER
    joint_limit_upper: ArmPose = robot_model.XARM7_HARD_UPPER
    max_tracking_error_deg: Positive | None
    max_joint_velocity_deg_per_s: Annotated[StrictFloat, Field(ge=degrees(0.0001), le=180)]
    max_joint_acceleration_deg_per_s2: Annotated[StrictFloat, Field(ge=degrees(0.01), le=degrees(20))]
    max_joint_jerk_deg_per_s3: Positive

    servo_hz: Positive
    feedback_hz: Positive
    feedback_max_age_s: Positive
    standstill_position_tolerance_rad: Positive
    standstill_velocity_tolerance_rad_s: Positive
    home_speed_deg_s: Annotated[StrictFloat, Field(ge=degrees(0.0001))]

    @property
    def max_joint_velocity_rad_per_s(self) -> float:
        return radians(self.max_joint_velocity_deg_per_s)

    def within_standstill_speed(self, qvel: np.ndarray) -> bool:
        return bool(np.max(np.abs(qvel)) <= self.standstill_velocity_tolerance_rad_s)

    def model_post_init(self, context):
        limits = self.joint_limit_lower, self.joint_limit_upper
        robot_model.validate_joint_limits("arm", limits, robot_model.XARM7_RATED_LIMITS)
        robot_model.validate_arm_target(self.home_qpos, *limits)
        sampling_period_ns(self.servo_hz)
        reject_if(sampling_period_ns(self.feedback_hz) >= int(self.feedback_max_age_s * 1e9), "arm feedback too slow")

class XHandConfig(Config):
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
    submission_budget_s: Annotated[StrictFloat, Field(ge=1e-9)]
    max_joint_speed_rad_s: Positive

    tactile_max_age_s: Positive
    tactile_calibration_samples: Annotated[StrictInt, Field(ge=2)]
    tactile_calibration_interval_s: Annotated[StrictFloat, Field(ge=1e-9)]
    tactile_calibration_timeout_s: Positive
    tactile_contact_limits: tuple[Positive, Positive]
    tactile_residual_limits: tuple[Positive, Positive]

    home_tolerance_deg: Positive

    def model_post_init(self, context):
        require(self.comm_type != "ethercat" or "/" not in (self.device_name or ""), "invalid EtherCAT interface")
        limits = self.qpos_min_rad, self.qpos_max_rad
        robot_model.validate_joint_limits("hand", limits, robot_model.XHAND_RATED_LIMITS)
        robot_model.validate_hand_target(self.home_qpos_rad, *limits)
        require(self.feedback_max_age_ns > FEEDBACK_PERIOD_NS, "invalid hand feedback age")

        # 上一次写入后若没有新反馈，保持动作需要先读再写。
        if self.enabled:
            require(
                2 * self.submission_budget_ns < self.hold_max_age_ns,
                f"XHand hold requires 2 * hand.submission_budget_s < {self.hold_max_age_ns / 1e9} s",
            )

        required_ns = (self.tactile_calibration_samples + 1) * round(self.tactile_calibration_interval_s * 1e9)
        require(int(self.tactile_calibration_timeout_s * 1e9) > required_ns, "insufficient tactile calibration time")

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

class CameraConfig(Config):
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

class VRConfig(Config):
    transport: Literal["tcp_server", "tcp_client", "udp"]
    host: Annotated[Name, Field(pattern=r"^[^\s\x00]+$")]
    port: Annotated[Count, Field(le=65535)]

def _ordered_workspace(bounds):
    lower, upper = np.reshape(bounds, (2, 3))
    reject_if(np.any(lower >= upper), "workspace bounds must be ordered")
    return bounds

Workspace = Annotated[tuple[StrictFloat, ...], Field(min_length=6, max_length=6), AfterValidator(_ordered_workspace)]

class IKConfig(Config):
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

class LandmarkConfig(Config):
    min_bone_m: Positive
    max_bone_m: Positive
    min_palm_span_m: Positive
    min_flexion_projection_m: Positive

    def model_post_init(self, context):
        reject_if(self.min_bone_m >= self.max_bone_m, "invalid bone length interval")

class HandRetargetingConfig(Config):
    low_pass_cutoff_hz: Positive
    joint_margin_rad: Nonnegative
    max_evaluations: Annotated[StrictInt, Field(ge=2)]
    max_solve_time_s: Positive
    landmarks: LandmarkConfig
    ftol_abs: Positive
    scaling: Positive
    project_dist: Positive
    escape_dist: Positive
    eta1: Positive

    def model_post_init(self, context):
        reject_if(self.project_dist >= self.escape_dist, "DexPilot requires project_dist < escape_dist")

class AnchorConfig(Config):
    wrist_stability_m: Positive
    wrist_stability_deg: Annotated[Positive, Field(lt=180)]
    tip_stability_m: Positive
    hand_stability_deg: Annotated[Positive, Field(lt=180)]
    min_duration_s: Positive
    arm_samples: Annotated[StrictInt, Field(ge=2)]
    hand_intervals: Count

class TeleopConfig(Config):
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

class JogConfig(Config):
    control_hz: Positive
    target_max_age_s: Positive
    delta_pos_m: Positive
    delta_rpy_rad: Positive

class RunConfig(Config):
    num_episodes: Count
    max_duration_s: Positive | Literal["none"]
    seed: StrictInt
    inference_steps: Count | None
    device: Name

class ReplayConfig(Config):
    max_start_error_deg: Annotated[Positive, Field(le=10)]
    endpoint_dwell_s: Positive

class ExecutionConfig(Config):
    action_steps: Count | None
    mode: Literal["sync", "async", "rtc"]
    prefetch_steps: Count | None
    rtc_guidance_cap: Nonnegative | None

    max_prediction_age_s: Positive
    policy_stall_timeout_s: Positive
    hoi_max_age_s: Positive
    hoi_start_timeout_s: Positive

    def model_post_init(self, context):
        require(
            (self.mode != "sync") == (self.prefetch_steps is not None),
            "prefetch_steps is required only for async and rtc",
        )
        require((self.mode == "rtc") == (self.rtc_guidance_cap is not None), "only rtc requires rtc_guidance_cap")
        require(self.policy_stall_timeout_s > self.max_prediction_age_s, "stall timeout must exceed prediction age")

class TemplateSamplingConfig(Config):
    seed: Index
    candidates_per_point: Annotated[StrictInt, Field(ge=2)]
    hand_min_area_m2: Nonnegative

class PointCloudFilter(Config):
    depth_range_m: tuple[Positive, Positive]
    edge_jump_m: Positive
    edge_surface_band_m: Positive
    depth_min_support: Annotated[Count, Field(le=8)]
    edge_min_support: Annotated[Count, Field(le=8)]

    voxel_size_m: Positive
    outlier_radius_m: Positive
    outlier_min_neighbors: Count

    def model_post_init(self, context):
        reject_if(self.depth_range_m[0] >= self.depth_range_m[1], "invalid depth range")

class PointCloudConfig(Config):
    remove_table: StrictBool
    num_points: Count
    table_margin_m: Nonnegative | None
    workspace: Workspace
    min_component_points: Annotated[StrictInt, Field(ge=2)] | None
    filter: PointCloudFilter

    def model_post_init(self, context):
        require(not self.remove_table or self.table_margin_m is not None, "missing table margin")

class HandEyeConfig(Config):
    marker_id: Annotated[Index, Field(lt=50)]
    marker_size_m: Positive
    capture_frames: Count
    frame_timeout_s: Positive
    min_detected_frames: Annotated[StrictInt, Field(ge=2)]

    max_reprojection_rms_px: Positive
    max_position_spread_m: Positive
    max_rotation_spread_deg: Positive

    min_samples: Annotated[StrictInt, Field(ge=4)]
    min_rotation_deg: Annotated[Positive, Field(lt=180)]
    min_axis_separation_deg: Annotated[Positive, Field(le=90)]
    max_position_rms_mm: Positive
    max_rotation_rms_deg: Positive

    def model_post_init(self, context):
        reject_if(self.min_detected_frames > self.capture_frames, "too few frames for marker detection")

class TablePlaneConfig(Config):
    capture_frames: Count
    inlier_distance_m: Positive
    max_tilt_deg: Annotated[Positive, Field(lt=90)]
    min_inlier_points: Annotated[StrictInt, Field(ge=3)]
    min_inlier_ratio: Annotated[Positive, Field(le=1)]
    max_points_per_frame: Annotated[StrictInt, Field(ge=3)]
    max_evaluated_points: Annotated[StrictInt, Field(ge=3)]
    ransac_trials: Count
    refinement_steps: Count
    seed: Index

    def model_post_init(self, context):
        if self.min_inlier_points > min(self.max_evaluated_points, self.capture_frames * self.max_points_per_frame):
            raise ValueError("not enough points for plane")

class VRHeadingConfig(Config):
    prepare_s: Positive
    tracking_timeout_s: Positive
    duration_s: Positive
    min_samples: Annotated[StrictInt, Field(ge=2)]
    outlier_sigma: Positive
    max_std_deg: Positive

class CalibrationConfig(Config):
    hand_eye: HandEyeConfig
    table_plane: TablePlaneConfig
    vr_heading: VRHeadingConfig

class EnvironmentConfig(Config):
    workspace: Workspace
    eef_workspace_tolerance_m: Nonnegative
    calibration_dir: Name
    hand_template_dir: Name | None

    @property
    def eef_bounds_m(self) -> np.ndarray:
        """基座系 custom_eef_link 的最终容许范围，形状为 [下界/上界, xyz]。"""
        return np.reshape(self.workspace, (2, 3)) + np.array([[-1.0], [1.0]]) * self.eef_workspace_tolerance_m

    @property
    def calibration_root(self) -> Path:
        return (PROJECT_DIR / Path(self.calibration_dir).expanduser()).resolve()

class RealConfig(Config):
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
    ik: IKConfig
    run: RunConfig
    replay: ReplayConfig
    calibration: CalibrationConfig
    template_sampling: TemplateSamplingConfig

    def control_period_ns(self, hz: float) -> int:
        period_ns = sampling_period_ns(hz)
        if self.hand.enabled:
            require(hz <= MAX_COMMAND_HZ, f"XHand rate must be in (0,{MAX_COMMAND_HZ}] Hz")
            require(period_ns > self.hand.submission_budget_ns, "hand submission budget must fit one control period")
            require(period_ns >= sampling_period_ns(self.arm.servo_hz), "arm.servo_hz below joint control frequency")
        return period_ns

    def load_pointcloud_plane(self) -> tuple[float, float, float, float] | None:
        if not self.pointcloud.remove_table:
            return None

        # 单独读取配置无需加载 OpenCV 和 Numba。
        from dexmani_real.geometry.calibration import load_table_plane

        return load_table_plane(self.environment.calibration_root / "table_plane.json")

def load_config(path: str | Path | None = None) -> RealConfig:
    settings = read_yaml(PRESET_DIR / "defaults.yaml") | read_yaml(PRESET_DIR / "devices.yaml")
    if path is not None:
        overrides = read_yaml(Path(path).expanduser())
        if isinstance((execution := overrides.get("execution")), dict) and execution.get("mode") == "rtc":
            merge(settings, read_yaml(PRESET_DIR / "rtc.yaml"))
        merge(settings, overrides)

    if settings.get("hoi_tracking") is not None:
        from cordvip_geometry import TrackingConfig

        settings["hoi_tracking"] = TrackingConfig(**settings["hoi_tracking"])
    return RealConfig(**settings)
