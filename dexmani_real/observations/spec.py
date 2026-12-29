from collections.abc import Collection
from dexmani_real.configs.real import FEEDBACK_HZ, HOI_POINT_SHAPE
from dexmani_real.geometry.pose import EEF_POSE_DIM
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF, XHAND_FINGERTIP_LINK_NAMES
from dexmani_real.observations.alignment import history_lengths
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.utils import require

JOINT_INPUTS = ("arm_qpos", "hand_qpos")
HAND_FK_FIELDS = ("fingertip_xyz", "hand_pointcloud")
TACTILE_CHANNEL_BY_FIELD = {"finger_tactile_force": "aggregate", "taxel_tactile_force": "dense"}

CAMERA_PARAMETERS = ("camera_intrinsic", "camera_extrinsic")
VISUAL_FIELDS = ("rgb", "depth", *CAMERA_PARAMETERS, "point_cloud", "object_pointcloud")
OBSERVATION_FIELDS = ("joint_state", "eef_pose", *HAND_FK_FIELDS, *TACTILE_CHANNEL_BY_FIELD, *VISUAL_FIELDS)
POLICY_OBSERVATIONS = set(OBSERVATION_FIELDS) - {"depth"}

FIXED_OBSERVATION_SHAPES: dict[str, tuple[int, ...]] = {
    "joint_state": (ARM_DOF + HAND_DOF,),
    "camera_intrinsic": (9,),
    "camera_extrinsic": (12,),
    "eef_pose": (EEF_POSE_DIM,),
    "fingertip_xyz": (len(XHAND_FINGERTIP_LINK_NAMES), 3),
    "object_pointcloud": HOI_POINT_SHAPE,
    **{key: HAND_STATE_DTYPE[f"tactile_{channel}"].shape for key, channel in TACTILE_CHANNEL_BY_FIELD.items()},
}

class ObservationSpec:
    def __init__(self, fields: Collection[str], runtime):
        selected = set(fields)
        if unknown := selected.difference(OBSERVATION_FIELDS):
            raise ValueError(f"unknown observation fields: {sorted(unknown)}")
        self.fields = tuple(fields)
        self.runtime = runtime

        clouds = selected & {"point_cloud", "object_pointcloud"}
        require(len(clouds) <= 1, "场景点云和物体点云使用不同的配图时间，请分别导出")
        self.cloud_field = next(iter(clouds), None)
        self.scene = self.cloud_field == "point_cloud"
        self.hoi = self.cloud_field == "object_pointcloud"
        self.rgb = "rgb" in selected
        self.depth = "depth" in selected

        self.needs_camera = not selected.isdisjoint(VISUAL_FIELDS)
        self.needs_extrinsics = self.cloud_field is not None or "camera_extrinsic" in selected
        self.needs_rgb = self.rgb or self.scene
        self.needs_depth = self.depth or self.cloud_field is not None
        self.needs_images = self.needs_rgb or self.depth

        # 点云和成对图像使用较早的来源时间，单通道只看本通道。
        self.camera_clock: str | None = None
        if self.cloud_field or (self.rgb and self.depth):
            self.camera_clock = "timestamp_ns"
        elif self.rgb:
            self.camera_clock = "rgb_timestamp_ns"
        elif self.depth:
            self.camera_clock = "depth_timestamp_ns"

        self.tactile_fields = {name: channel for name, channel in TACTILE_CHANNEL_BY_FIELD.items() if name in selected}

        # 基座系手部几何依赖臂和手，末端位姿只需臂。
        eef_inputs = ("arm_qpos",) if "eef_pose" in selected else ()
        self.fk_inputs = JOINT_INPUTS if selected.intersection(HAND_FK_FIELDS) else eef_inputs
        self.joint_inputs = JOINT_INPUTS if "joint_state" in selected else self.fk_inputs

        lengths = history_lengths(
            runtime.arm.feedback_hz,
            runtime.arm.feedback_max_age_s,
            runtime.hand.feedback_max_age_s,
        )
        # 多路同时缺帧时，按臂、手、相机的顺序报告首个缺失源。
        self.history_lengths: dict[str, int] = {}
        if self.joint_inputs:
            self.history_lengths["arm"] = lengths["arm"]
        if "hand_qpos" in self.joint_inputs or self.tactile_fields:
            self.history_lengths["hand"] = lengths["hand"]
        if self.camera_clock:
            self.history_lengths["camera"] = lengths["camera"]

    def alignment_metadata(self) -> dict:
        """新增一种模态可能改变整组观测的参考时间，所有字段都要保留完整的对齐条件。"""
        runtime = self.runtime
        alignment: dict = {
            "reference": "min_latest_visible",
            "joint_interpolation": "linear_bracket_2_periods",
            "tactile_sampling": "last_valid_per_finger",
            "joints": list(self.joint_inputs),
            "tactile": list(self.tactile_fields.values()),
        }
        for name, hz in (("arm", runtime.arm.feedback_hz), ("hand", FEEDBACK_HZ)):
            if name in self.history_lengths:
                alignment[f"{name}_hz"] = hz
                alignment[f"{name}_max_age_s"] = getattr(runtime, name).feedback_max_age_s

        if self.camera_clock:
            alignment.update(camera_clock=self.camera_clock, camera_hz=runtime.camera.fps, max_offset_periods=1)
            alignment["image"] = "tracked_source" if self.hoi else "nearest"
        return alignment
