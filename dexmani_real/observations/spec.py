from collections.abc import Collection
from dexmani_real.configs.real import FEEDBACK_HZ, HOI_POINT_SHAPE
from dexmani_real.geometry.pose import EEF_POSE_DIM
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF, XHAND_FINGERTIP_LINK_NAMES
from dexmani_real.observations.alignment import history_lengths
from dexmani_real.observations.streams import CAMERA_TIMESTAMPS
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.utils import require

FEEDBACK_CHECK = "publication_and_confirmation"
JOINT_INPUTS = ("arm_qpos", "hand_qpos")
HAND_FK_FIELDS = ("fingertip_xyz", "hand_pointcloud", "taxel_xyz")
POINT_CLOUD_FIELDS = ("point_cloud", "hand_pointcloud", "object_pointcloud")
TACTILE_CHANNEL_BY_FIELD = {"finger_tactile_force": "aggregate", "taxel_tactile_force": "dense"}
HAND_SAMPLE_FIELDS = ("hand_current_ma", *TACTILE_CHANNEL_BY_FIELD)

CAMERA_PARAMETERS = ("camera_intrinsic", "camera_extrinsic")
IMAGE_FIELDS = ("rgb", "depth", "point_cloud")
VISUAL_FIELDS = ("rgb", "depth", *CAMERA_PARAMETERS, "point_cloud", "object_pointcloud")
OBSERVATION_FIELDS = (
    "joint_state", "eef_pose", "hand_current_ma",
    *HAND_FK_FIELDS, *TACTILE_CHANNEL_BY_FIELD, *VISUAL_FIELDS,
)
DYNAMIC_OBSERVATIONS = frozenset(OBSERVATION_FIELDS).difference(CAMERA_PARAMETERS)

FIXED_OBSERVATION_SHAPES: dict[str, tuple[int, ...]] = {
    "joint_state": (ARM_DOF + HAND_DOF,),
    "camera_intrinsic": (9,),
    "camera_extrinsic": (12,),
    "eef_pose": (EEF_POSE_DIM,),
    "fingertip_xyz": (len(XHAND_FINGERTIP_LINK_NAMES), 3),
    "hand_current_ma": (HAND_DOF,),
    "object_pointcloud": HOI_POINT_SHAPE,
    **{key: HAND_STATE_DTYPE[f"tactile_{channel}"].shape for key, channel in TACTILE_CHANNEL_BY_FIELD.items()},
}
POLICY_OBSERVATIONS = {"joint_state", "rgb", *CAMERA_PARAMETERS, *POINT_CLOUD_FIELDS}

def aligned_columns(fields: Collection[str]) -> tuple[str, ...]:
    """从对齐结果直接保存的标量列。纯动作和固定标定没有动态来源。"""
    dynamic = DYNAMIC_OBSERVATIONS.intersection(fields)
    if not dynamic:
        return ()
    names = ["reference_ns", "source_ns"]
    if not dynamic.isdisjoint(VISUAL_FIELDS):
        names.append("image_sequence")
    if not dynamic.isdisjoint(HAND_SAMPLE_FIELDS):
        names.append("hand_sample_sequence")
    return tuple(names)

class ObservationSpec:
    def __init__(self, fields: Collection[str], runtime, *, alignment: dict | None = None):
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

        self.needs_extrinsics = self.cloud_field is not None or "camera_extrinsic" in selected
        self.needs_rgb = self.rgb or self.scene
        self.needs_images = self.needs_rgb or self.depth

        # 点云和成对图像使用较早的来源时间，单通道只看本通道。
        self.camera_clock: str | None = None
        if self.cloud_field or (self.rgb and self.depth):
            self.camera_clock = "timestamp_ns"
        elif self.rgb:
            self.camera_clock = "rgb_timestamp_ns"
        elif self.depth:
            self.camera_clock = "depth_timestamp_ns"
        elif alignment is not None and "camera_clock" in alignment:
            # 只读取状态的策略仍需复现导出时使用的相机时钟。
            require(alignment["image"] == "nearest", "跟踪帧对齐需要 object_pointcloud")
            self.camera_clock = alignment["camera_clock"]
            require(self.camera_clock in CAMERA_TIMESTAMPS, "invalid alignment camera clock")
        self.needs_camera = bool(self.camera_clock) or not selected.isdisjoint(CAMERA_PARAMETERS)
        self.needs_depth = self.camera_clock in ("timestamp_ns", "depth_timestamp_ns")

        # 模型可以省略导出时的图像列，但同一帧组仍受原来的图像时效约束。
        inherited_images = (
            alignment is not None
            and "camera_clock" in alignment
            and alignment["image_max_age_s"] is not None
        )
        self.image_max_age_s = runtime.camera.max_frame_age_s if self.needs_images or inherited_images else None
        self.camera_max_age_s = self.image_max_age_s
        if self.hoi:
            hoi_age_s = runtime.execution.hoi_max_age_s
            self.camera_max_age_s = hoi_age_s if self.image_max_age_s is None else min(hoi_age_s, self.image_max_age_s)

        self.tactile_fields = {
            name: channel for name, channel in TACTILE_CHANNEL_BY_FIELD.items() if name in selected
        }
        self.hand_current = "hand_current_ma" in selected
        self.needs_hand_sample = self.hand_current or bool(self.tactile_fields)
        self.paired_taxels = "taxel_xyz" in selected and "taxel_tactile_force" in selected

        # 基座系手部几何依赖臂和手，末端位姿只需臂。
        # 与触觉配对的触点另按逐指采样时间做 FK。
        eef_inputs = ("arm_qpos",) if "eef_pose" in selected else ()
        reference_fields = selected - {"taxel_xyz"} if self.paired_taxels else selected
        self.fk_inputs = eef_inputs if reference_fields.isdisjoint(HAND_FK_FIELDS) else JOINT_INPUTS

        # 模型省略的关节列仍可能约束导出时的插值区间。
        alignment_joints = () if alignment is None else alignment["joints"]
        self.measured_inputs = JOINT_INPUTS if "joint_state" in selected else self.fk_inputs
        self.joint_inputs = tuple(
            key for key in JOINT_INPUTS if key in self.measured_inputs or key in alignment_joints
        )

        lengths = history_lengths(
            runtime.arm.feedback_hz,
            runtime.arm.feedback_max_age_s,
            runtime.hand.feedback_max_age_s,
        )

        # 冻结窗口只用于选样和插值。图像、电流和触觉计数按选中的序号另取。
        feedback = () if alignment is None else alignment["feedback"]
        self.history_fields: dict[str, tuple[str, ...]] = {}
        self.clock_only: set[str] = set()
        for name in ("arm", "hand"):
            needs_qpos = f"{name}_qpos" in self.joint_inputs or self.paired_taxels
            needs_sample = name == "hand" and self.needs_hand_sample
            if not (needs_qpos or needs_sample):
                if name not in feedback:
                    continue
                self.clock_only.add(name)

            columns: tuple[str, ...] = ("timestamp_ns", "qpos") if needs_qpos else ("timestamp_ns",)
            if needs_sample:
                columns += tuple(f"tactile_{channel}_timestamp_ns" for channel in self.tactile_fields.values())
            self.history_fields[name] = columns

        if self.camera_clock:
            self.history_fields["camera"] = (
                CAMERA_TIMESTAMPS if self.camera_clock == "timestamp_ns" else (self.camera_clock,)
            )
        self.history_lengths = {
            name: 1 if name in self.clock_only else lengths[name] for name in self.history_fields
        }

    def alignment_metadata(self) -> dict:
        """记录整组观测共享的参考时间和采样条件。"""
        runtime = self.runtime
        alignment: dict = {
            "reference": "min_latest_visible",
            "feedback_check": FEEDBACK_CHECK,
            "joint_interpolation": "linear_bracket_2_periods",
            "joints": list(self.joint_inputs),
            "feedback": {
                name: {"hz": hz, "max_age_s": getattr(runtime, name).feedback_max_age_s}
                for name, hz in (("arm", runtime.arm.feedback_hz), ("hand", FEEDBACK_HZ))
                if name in self.history_lengths
            },
        }

        if self.camera_clock:
            alignment.update(camera_clock=self.camera_clock, camera_hz=runtime.camera.fps, max_offset_periods=1)
            alignment["image"] = "tracked_source" if self.hoi else "nearest"
        return alignment
