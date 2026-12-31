from math import degrees, radians
from pathlib import Path
from typing import Annotated, Any, Literal
import numpy as np
import yaml
from mergedeep import merge
from pydantic import AfterValidator, BaseModel, Field, StrictBool, StrictFloat, StrictInt
from dexmani_real.configs import RULES, Count, Index, Name, Nonnegative, Positive
from dexmani_real.kinematics import robot_model
from dexmani_real.paths import ASSET_DIR, PROJECT_DIR
from dexmani_real.utils import reject_if, require, sampling_period_ns

PRESET_DIR = Path(__file__).resolve().with_name("presets")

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

MAX_COMMAND_HZ = 83
FEEDBACK_HZ = 30
FEEDBACK_PERIOD_NS = round(1e9 / FEEDBACK_HZ)

# 回看最多占用半个反馈环，给并发采样和录制留出余量。
FEEDBACK_CAPACITY = 64

XYZRGB_DIM = 6
HOI_NUM_POINTS = 1024
HOI_POINT_SHAPE = (HOI_NUM_POINTS, 3)

class Config(BaseModel):
    model_config = {**RULES, "frozen": True, "validate_default": True}

    def updated(self, **changes):
        return type(self)(**(vars(self) | changes))

class XArm7Config(Config):
    ip: Name
    tcp_load_mass_kg: Nonnegative
    tcp_load_cog_mm: tuple[StrictFloat, StrictFloat, StrictFloat]

    home_qpos: ArmPose
    joint_limit_lower: ArmPose = robot_model.RATED_LIMITS["arm"][0]
    joint_limit_upper: ArmPose = robot_model.RATED_LIMITS["arm"][1]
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

    def model_post_init(self, context):
        limits = self.joint_limit_lower, self.joint_limit_upper
        robot_model.validate_joint_limits("arm", limits)
        robot_model.validate_arm_target(self.home_qpos, *limits)

        sampling_period_ns(self.servo_hz)
        reject_if(
            sampling_period_ns(self.feedback_hz) >= int(self.feedback_max_age_s * 1e9),
            "arm feedback too slow",
        )

class XHandConfig(Config):
    enabled: StrictBool
    comm_type: Literal["ethercat", "serial"]
    device_name: Name | None
    baudrate: Count
    device_id: Annotated[Index, Field(le=125)]

    home_qpos_deg: HandPose
    qpos_min_rad: HandPose
    qpos_max_rad: HandPose = robot_model.RATED_LIMITS["hand"][1]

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
        require(
            self.comm_type != "ethercat" or "/" not in (self.device_name or ""),
            "invalid EtherCAT interface",
        )

        limits = self.qpos_min_rad, self.qpos_max_rad
        robot_model.validate_joint_limits("hand", limits)
        robot_model.validate_hand_target(self.home_qpos_rad, *limits)
        require(self.feedback_max_age_ns > FEEDBACK_PERIOD_NS, "invalid hand feedback age")

        # 上一次写入后若没有新反馈，保持动作需要先读再写。
        if self.enabled:
            hold_ns = self.hold_max_age_ns
            require(
                2 * self.submission_budget_ns < hold_ns,
                f"XHand hold requires 2 * hand.submission_budget_s < {hold_ns / 1e9} s",
            )

        required_ns = (self.tactile_calibration_samples + 1) * round(self.tactile_calibration_interval_s * 1e9)
        require(
            int(self.tactile_calibration_timeout_s * 1e9) > required_ns,
            "insufficient tactile calibration time",
        )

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

Workspace = Annotated[
    tuple[StrictFloat, ...],
    Field(min_length=6, max_length=6),
    AfterValidator(_ordered_workspace),
]

class IKConfig(Config):
    target_speed_deg_s: Positive = 90.0
    singularity_threshold: Annotated[Positive, Field(lt=1)] = 0.06
    action_ee_singularity_threshold: Annotated[Positive, Field(lt=1)] = 0.05
    max_joint_step_deg: Positive = 6.0
    workspace_margin_m: Nonnegative = 0.005
    max_tracking_error_deg: Positive = 25.0
    max_rate_change_ratio: Annotated[StrictFloat, Field(gt=1, le=2)] = 1.3333333333333333

    position_scale_m: Positive = 0.08
    joint_damping: Positive = 0.01
    lm_damping: Nonnegative = 2.0
    joint_margin_rad: Nonnegative = 0.001
    goal_tolerance: Positive = 1e-06
    min_relative_progress_per_rad: Nonnegative = 0.015

    joint_approach_s: Positive = 0.2
    workspace_approach_s: Positive = 0.1
    joint_normal_approach_s: Positive = 0.06
    workspace_step_fraction: Annotated[Positive, Field(le=1)] = 0.95
    workspace_tolerance_fraction: Annotated[Nonnegative, Field(le=1)] = 0.1
    edge_speed_rad_s: Positive = 0.2
    edge_slowdown_m: Positive = 0.01

class LandmarkConfig(Config):
    min_bone_m: Positive = 0.002
    max_bone_m: Positive = 0.18
    min_palm_span_m: Positive = 0.01
    min_flexion_projection_m: Positive = 0.002

    def model_post_init(self, context):
        reject_if(self.min_bone_m >= self.max_bone_m, "invalid bone length interval")

class HandRetargetingConfig(Config):
    min_cutoff_hz: Positive
    beta_hz_per_rad: Nonnegative
    joint_margin_rad: Nonnegative = radians(1)
    max_evaluations: Annotated[StrictInt, Field(ge=2)] = 300
    max_solve_time_s: Positive = 0.025
    landmarks: LandmarkConfig = Field(default_factory=LandmarkConfig)
    ftol_abs: Positive = 1e-08

    scaling: Positive
    project_dist: Positive
    escape_dist: Positive
    eta1: Positive = 0.008
    grip_weight_m_per_rad: Positive

    def model_post_init(self, context):
        reject_if(self.project_dist >= self.escape_dist, "DexPilot requires project_dist < escape_dist")

class AnchorConfig(Config):
    wrist_stability_m: Positive = 0.005
    wrist_stability_deg: Annotated[Positive, Field(lt=180)] = 3.0
    tip_stability_m: Positive = 0.002
    hand_stability_deg: Annotated[Positive, Field(lt=180)] = 5.0
    min_duration_s: Positive = 0.1
    hand_intervals: Count = 3

class TeleopConfig(Config):
    control_hz: Positive
    vr_pos_scale: Positive

    wrist_min_cutoff_hz: Positive
    wrist_position_beta_hz_per_m: Nonnegative
    wrist_rotation_beta_hz_per_rad: Nonnegative
    max_position_lead_m: Positive = 0.06
    max_rotation_lead_deg: Annotated[Positive, Field(lt=180)] = 60.0

    vr_max_pair_skew_s: Positive = 0.05
    vr_stale_threshold_s: Positive = 0.5
    target_max_age_s: Positive = 0.25
    vr_max_wrist_speed_m_s: Positive = 1.4
    vr_max_wrist_angular_speed_deg_s: Positive = 650.0
    anchor: AnchorConfig = Field(default_factory=AnchorConfig)

class JogConfig(Config):
    control_hz: Positive = 30.0
    target_max_age_s: Positive = 0.25
    delta_pos_m: Positive = 0.008
    delta_rpy_rad: Positive = 0.03

class RunConfig(Config):
    num_episodes: Count
    max_duration_s: Positive | Literal["none"]
    output_root: Name | None = None

class ReplayConfig(Config):
    max_start_error_deg: Annotated[Positive, Field(le=10)] = 10.0
    endpoint_dwell_s: Positive = 0.5

class ExecutionConfig(Config):
    mode: Literal["sync", "async", "rtc"]
    device: Name
    seed: StrictInt
    action_steps: Count | None
    inference_steps: Count | None

    # Pydantic 只向默认值工厂传入已验证的字段，mode 须先声明。
    prefetch_steps: Count | None = Field(
        default_factory=lambda data: 1 if data.get("mode") in ("async", "rtc") else None,
    )
    rtc_guidance_cap: Nonnegative | None = Field(
        default_factory=lambda data: 10.0 if data.get("mode") == "rtc" else None,
    )

    max_prediction_age_s: Positive = 0.25
    policy_stall_timeout_s: Positive = 1.0

    hoi_max_age_s: Positive = 0.25
    hoi_start_timeout_s: Positive = 120.0

    def model_post_init(self, context):
        require(
            (self.mode != "sync") == (self.prefetch_steps is not None),
            "prefetch_steps is required only for async and rtc",
        )
        require(
            (self.mode == "rtc") == (self.rtc_guidance_cap is not None),
            "only rtc requires rtc_guidance_cap",
        )
        require(
            self.policy_stall_timeout_s > self.max_prediction_age_s,
            "stall timeout must exceed prediction age",
        )

class TemplateSamplingConfig(Config):
    seed: Index = 0
    candidates_per_point: Annotated[StrictInt, Field(ge=2)] = 8
    hand_min_area_m2: Nonnegative = 0.0001

class PointCloudFilter(Config):
    depth_range_m: tuple[Positive, Positive] = (0.3, 1.5)
    edge_jump_m: Positive = 0.03
    depth_min_support: Annotated[Count, Field(le=8)] = 2

    voxel_size_m: Positive = 0.005
    outlier_radius_m: Positive = 0.012
    outlier_min_neighbors: Count = 6

    def model_post_init(self, context):
        reject_if(self.depth_range_m[0] >= self.depth_range_m[1], "invalid depth range")

class PointCloudConfig(Config):
    num_points: Count
    table_margin_m: Nonnegative | None
    workspace: Workspace
    min_component_points: Annotated[StrictInt, Field(ge=2)] | None = 10
    filter: PointCloudFilter = Field(default_factory=PointCloudFilter)

    @property
    def remove_table(self) -> bool:
        return self.table_margin_m is not None

class HandEyeConfig(Config):
    marker_id: Annotated[Index, Field(lt=50)]
    marker_size_m: Positive
    capture_frames: Count = 5
    frame_timeout_s: Positive = 2.0
    min_detected_frames: Annotated[StrictInt, Field(ge=2)] = 4

    max_reprojection_rms_px: Positive = 1.0
    max_position_spread_m: Positive = 0.005
    max_rotation_spread_deg: Positive = 3.0

    min_samples: Annotated[StrictInt, Field(ge=4)] = 10
    min_rotation_deg: Annotated[Positive, Field(lt=180)] = 5.0
    min_axis_separation_deg: Annotated[Positive, Field(le=90)] = 15.0
    max_position_rms_mm: Positive = 5.0
    max_rotation_rms_deg: Positive = 3.0

    def model_post_init(self, context):
        reject_if(self.min_detected_frames > self.capture_frames, "too few frames for marker detection")

class TablePlaneConfig(Config):
    capture_frames: Count = 30
    inlier_distance_m: Positive = 0.006
    min_xy_std_m: Positive = 0.03
    max_tilt_deg: Annotated[Positive, Field(lt=90)] = 20.0

    min_inlier_points: Annotated[StrictInt, Field(ge=3)] = 1000
    min_inlier_ratio: Annotated[Positive, Field(le=1)] = 0.2
    max_points_per_frame: Annotated[StrictInt, Field(ge=3)] = 30000
    max_evaluated_points: Annotated[StrictInt, Field(ge=3)] = 60000
    ransac_trials: Count = 500
    seed: Annotated[Index, Field(le=2**32 - 1)] = 0

    def model_post_init(self, context):
        if self.min_inlier_points > min(
            self.max_evaluated_points,
            self.capture_frames * self.max_points_per_frame,
        ):
            raise ValueError("not enough points for plane")

class VRHeadingConfig(Config):
    prepare_s: Positive = 6.0
    tracking_timeout_s: Positive = 120.0
    duration_s: Positive = 10.0
    min_samples: Annotated[StrictInt, Field(ge=2)] = 30
    outlier_sigma: Positive = 3.0
    max_std_deg: Positive = 2.0

class CalibrationConfig(Config):
    hand_eye: HandEyeConfig
    table_plane: TablePlaneConfig = Field(default_factory=TablePlaneConfig)
    vr_heading: VRHeadingConfig = Field(default_factory=VRHeadingConfig)

class EnvironmentConfig(Config):
    workspace: Workspace
    eef_workspace_tolerance_m: Nonnegative
    home_table_clearance_m: Positive = 0.010
    calibration_dir: Name
    hand_template_dir: Name | None
    hoi_task_dir: Name | None = None

    @property
    def eef_bounds_m(self) -> np.ndarray:
        """基座系 custom_eef_link 的最终容许范围，形状为 [下界/上界, xyz]。"""
        return np.reshape(self.workspace, (2, 3)) + np.array([[-1.0], [1.0]]) * self.eef_workspace_tolerance_m

    @property
    def calibration_root(self) -> Path:
        return (PROJECT_DIR / Path(self.calibration_dir).expanduser()).resolve()

    def hoi_directory(self, task_name: str) -> Path:
        if self.hoi_task_dir:
            return Path(self.hoi_task_dir).expanduser().resolve()
        validate_task_name(task_name)
        return ASSET_DIR / "pointcloud_template" / "object" / task_name

def validate_task_name(name: str) -> None:
    require(
        isinstance(name, str)
        and name.strip()
        and name not in (".", "..")
        and not any(c in name for c in ("/", "\\", "\0")),
        "expected a single task name",
    )

class ViewerConfig(Config):
    max_frames: Count | None = None
    contact_threshold: Nonnegative = 5.0  # 去偏后的 SDK 计数，仅用于显示。

EXPORT_PRESETS = {
    "rgb": ("joint_state", "rgb", "action", "action_ee"),
    "cloud": ("joint_state", "point_cloud", "action", "action_ee"),
    "hoi": ("joint_state", "hand_pointcloud", "object_pointcloud", "action"),
    "tactile": ("joint_state", "finger_tactile_force", "taxel_xyz", "taxel_tactile_force", "action"),
}

class ExportConfig(Config):
    presets: dict[Name, tuple[Name, ...]] = Field(default_factory=dict)
    sessions: dict[Name, Name] = Field(default_factory=dict)
    include: Annotated[tuple[Name, ...], Field(min_length=1)] | None = None
    holdout: Name | None = None

    def model_post_init(self, context):
        for name in self.sessions:
            validate_task_name(name)

        if self.presets:
            # 观测规格依赖本模块的设备常量，只在校验自定义预设时加载。
            from dexmani_real.actions import ACTION_SPECS
            from dexmani_real.observations.spec import validate_observations

            for name, fields in self.presets.items():
                require(name not in EXPORT_PRESETS, f"reserved export preset: {name}")
                require(
                    fields and len(fields) == len(set(fields)),
                    f"{name}: expected nonempty, distinct fields",
                )
                validate_observations(set(fields).difference(ACTION_SPECS))

    def fields(self, preset: str) -> tuple[str, ...]:
        presets = EXPORT_PRESETS | self.presets
        require(preset in presets, f"unknown preset {preset!r}, choose from {', '.join(presets)}")
        return presets[preset]

class RealConfig(Config):
    execution: ExecutionConfig
    arm: XArm7Config
    hand: XHandConfig

    teleop: TeleopConfig
    jog: JogConfig = Field(default_factory=JogConfig)
    vr: VRConfig
    camera: CameraConfig

    pointcloud: PointCloudConfig
    hand_num_points: Count
    hand_retargeting: HandRetargetingConfig
    environment: EnvironmentConfig
    hoi_tracking: Any = None
    ik: IKConfig = Field(default_factory=IKConfig)

    run: RunConfig
    replay: ReplayConfig = Field(default_factory=ReplayConfig)
    calibration: CalibrationConfig
    template_sampling: TemplateSamplingConfig = Field(default_factory=TemplateSamplingConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    viewer: ViewerConfig = Field(default_factory=ViewerConfig)

    def control_period_ns(self, hz: float) -> int:
        period_ns = sampling_period_ns(hz)
        if self.hand.enabled:
            require(hz <= MAX_COMMAND_HZ, f"XHand rate must be in (0,{MAX_COMMAND_HZ}] Hz")
            require(
                period_ns > self.hand.submission_budget_ns,
                "hand submission budget must fit one control period",
            )
            require(
                period_ns >= sampling_period_ns(self.arm.servo_hz),
                "arm.servo_hz below joint control frequency",
            )
        return period_ns

def load_config(path: str | Path | None = None) -> RealConfig:
    settings = read_yaml(PRESET_DIR / "defaults.yaml") | read_yaml(PRESET_DIR / "devices.yaml")
    if path is not None:
        merge(settings, read_yaml(Path(path).expanduser()))

    if settings.get("hoi_tracking") is not None:
        from cordvip_geometry import TrackingConfig

        settings["hoi_tracking"] = TrackingConfig(**settings["hoi_tracking"])

    return RealConfig(**settings)
