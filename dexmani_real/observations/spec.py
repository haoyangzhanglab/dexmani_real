from collections.abc import Collection, Mapping

import numpy as np
from pydantic_core import to_jsonable_python

from dexmani_real.configs.real import FEEDBACK_HZ, HOI_POINT_SHAPE, PointCloudConfig
from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.geometry.pose import EEF_POSE_DIM
from dexmani_real.geometry.sampling import geometry_id
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF, XHAND_FINGERTIP_LINK_NAMES
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.utils import positive_number, require

JOINT_INPUTS = ("arm_qpos", "hand_qpos")
HAND_FK_FIELDS = ("fingertip_xyz", "hand_pointcloud")
CAMERA_CLOCKS = {"rgb": "rgb_timestamp_ns", "depth": "depth_timestamp_ns"}
CAMERA_CLOCKS.update(point_cloud="timestamp_ns", object_pointcloud="timestamp_ns")
TACTILE_CHANNEL_BY_FIELD = {"finger_tactile_force": "aggregate", "taxel_tactile_force": "dense"}
ALIGNMENT_RULES = {
    "reference": "min_latest_visible",
    "joint_interpolation": "linear_bracket_2_periods",
    "tactile_sampling": "last_valid_per_finger",
}
# 原生深度可单独导出，用于检查投影。在线策略通过场景云消费深度。
VISUAL_FIELDS = ("rgb", "depth", "camera_intrinsic", "camera_extrinsic", "point_cloud", "object_pointcloud")
OBSERVATION_FIELDS = ("joint_state", "eef_pose", *HAND_FK_FIELDS, *TACTILE_CHANNEL_BY_FIELD, *VISUAL_FIELDS)
POLICY_OBSERVATIONS = set(OBSERVATION_FIELDS) - {"depth"}
# 这里仅列不随图像分辨率、预处理或手模板改变的特征。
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
    def __init__(self, fields: Collection[str]):
        selected = set(fields)
        if unknown := selected.difference(OBSERVATION_FIELDS):
            raise ValueError(f"unknown observation fields: {sorted(unknown)}")
        self.hoi, self.scene = "object_pointcloud" in selected, "point_cloud" in selected
        require(not self.hoi or not self.scene, "场景点云和物体点云使用不同的配图时间，请分别导出")
        self.fields, self.rgb, self.depth = tuple(fields), "rgb" in selected, "depth" in selected
        self.cloud_field = "object_pointcloud" if self.hoi else "point_cloud" if self.scene else None
        self.need_rgb = self.rgb or self.scene
        self.tactile_fields = {name: channel for name, channel in TACTILE_CHANNEL_BY_FIELD.items() if name in fields}
        # 只请求实测关节时无需创建 FK。手部几何还依赖机械臂末端位姿。
        self.fk_inputs: tuple[str, ...] = ("arm_qpos",) if "eef_pose" in selected else ()
        if selected.intersection(HAND_FK_FIELDS):
            self.fk_inputs = JOINT_INPUTS
        self.joint_inputs = JOINT_INPUTS if "joint_state" in selected else self.fk_inputs
        # 同时缺多路数据时，拒绝原因也应能跨进程复现。
        streams = [key.removesuffix("_qpos") for key in self.joint_inputs]
        if self.tactile_fields and "hand" not in streams:
            streams.append("hand")
        # 同时依赖两路图像时按较早的通道时钟配对，常量内外参不引入相机流。
        clocks = {CAMERA_CLOCKS[name] for name in fields if name in CAMERA_CLOCKS}
        self.camera_clock = "timestamp_ns" if len(clocks) > 1 else next(iter(clocks), None)
        if self.camera_clock:
            streams.append("camera")
        self.streams, self.use_camera_age = tuple(streams), self.rgb or self.depth or self.scene

    def alignment_metadata(self, runtime) -> dict:
        """新增一种模态可能改变整组观测的参考时间，所有字段都要保留完整的对齐条件。"""
        alignment: dict = dict(
            ALIGNMENT_RULES, joints=list(self.joint_inputs), tactile=list(self.tactile_fields.values())
        )
        if "arm" in self.streams:
            alignment["arm_hz"] = runtime.arm.feedback_hz
            alignment["arm_max_age_s"] = runtime.arm.feedback_max_age_s
        if "hand" in self.streams:
            alignment["hand_hz"] = FEEDBACK_HZ
            alignment["hand_max_age_s"] = runtime.hand.feedback_max_age_s
        if "camera" in self.streams:
            alignment.update(camera_clock=self.camera_clock, camera_hz=runtime.camera.fps, max_offset_periods=1)
            alignment["image"] = "tracked_source" if self.hoi else "nearest"
        return alignment


def scene_metadata(scene: PointCloudConfig, table_plane_abcd: tuple[float, float, float, float] | None) -> dict:
    config = to_jsonable_python(scene)
    filters = config.pop("filter")
    metadata: dict = {"xyz_unit": "m", "depth_geometry": NATIVE_RGBD, "config": config, **filters}
    if scene.remove_table:
        if table_plane_abcd is None:
            raise ValueError("remove_table requires a table plane")
        metadata["table_plane_abcd"] = list(table_plane_abcd)
    return metadata


def object_layout(template: Mapping[str, np.ndarray]) -> dict:
    """训练与部署共用模板的对象顺序、分段和点序。"""
    identity = geometry_id(template["offsets"].astype("<i8", copy=False), template["points_local"])
    return {"object_names": template["object_names"].tolist(), "template_id": identity}


def parse_object_processing(field):
    names, template = field.get("object_names"), field.get("template_id")
    require(isinstance(names, list) and names and len(set(names)) == len(names), "invalid object names")
    require(all(isinstance(n, str) and n.strip() for n in names + [template]), "invalid object template")
    config, repair = field.get("tracking_config"), field.get("repair_gaps")
    require(isinstance(config, dict) and type(repair) is bool, "invalid object tracking config")
    age = positive_number("object hold_max_age_s", field.get("hold_max_age_s"))
    settings = {"tracking_config": config, "repair_gaps": repair, "hold_max_age_s": age}
    return {"object_names": names, "template_id": template}, settings
