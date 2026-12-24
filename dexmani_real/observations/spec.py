"""训练、部署和命令行预览共享的字段、采样时钟与输入布局。"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import fields
from typing import TYPE_CHECKING

import numpy as np
from pydantic_core import to_jsonable_python

from dexmani_real import SCHEMA_VERSION
from dexmani_real.configs.real import FEEDBACK_HZ, HOI_NUM_POINTS, HOI_POINT_SHAPE, PointCloudConfig, PointCloudFilter
from dexmani_real.geometry.calibration import normalize_table_plane
from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.geometry.pose import EEF_POSE_DIM
from dexmani_real.geometry.sampling import geometry_id
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF, XHAND_FINGERTIP_LINK_NAMES
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE, TACTILE_SCALE_DIVISOR
from dexmani_real.utils import require
from dexmani_real.utils.timing import positive_number, sampling_period_ns

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig


JOINT_INPUTS = ("arm_qpos", "hand_qpos")
HAND_FK_FIELDS = ("fingertip_xyz", "hand_pointcloud")
CAMERA_CLOCKS = {
    "rgb": "rgb_timestamp_ns",
    "depth": "depth_timestamp_ns",
    "point_cloud": "timestamp_ns",
    "object_pointcloud": "timestamp_ns",
}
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


def hand_pointcloud_shape(spec: object) -> tuple[int, int]:
    count = spec.get("num_points") if isinstance(spec, dict) else None
    if type(count) is not int or count <= 0:
        raise ValueError("hand_pointcloud requires a positive integer num_points")
    return count, 3


class ObservationSpec:
    def __init__(self, fields: Collection[str]):
        selected = set(fields)
        if unknown := selected.difference(OBSERVATION_FIELDS):
            raise ValueError(f"unknown observation fields: {sorted(unknown)}")
        self.hoi = "object_pointcloud" in selected
        self.scene = "point_cloud" in selected
        if self.hoi and self.scene:
            raise ValueError("场景点云和物体点云使用不同的配图时间，请分别导出")
        self.fields = tuple(fields)
        self.rgb = "rgb" in fields
        self.depth = "depth" in fields
        self.cloud_field = "object_pointcloud" if self.hoi else "point_cloud" if self.scene else None
        self.need_rgb = self.rgb or self.scene
        self.tactile_fields = {name: channel for name, channel in TACTILE_CHANNEL_BY_FIELD.items() if name in fields}
        # 只请求实测关节时无需创建 FK。手部几何还依赖机械臂末端位姿。
        self.fk_inputs: tuple[str, ...] = ()
        if selected.intersection(HAND_FK_FIELDS):
            self.fk_inputs = JOINT_INPUTS
        elif "eef_pose" in selected:
            self.fk_inputs = ("arm_qpos",)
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
        self.streams = tuple(streams)
        self.use_camera_age = self.rgb or self.depth or self.scene

    def alignment_metadata(self, runtime: RealConfig) -> dict:
        """新增一种模态可能改变整组观测的参考时间，所有字段都要保留完整的对齐条件。"""
        alignment: dict = {
            **ALIGNMENT_RULES,
            "joints": list(self.joint_inputs),
            "tactile": list(self.tactile_fields.values()),
        }
        if "arm" in self.streams:
            alignment["arm_hz"] = runtime.arm.feedback_hz
            alignment["arm_max_age_s"] = runtime.arm.feedback_max_age_s
        if "hand" in self.streams:
            alignment["hand_hz"] = FEEDBACK_HZ
            alignment["hand_max_age_s"] = runtime.hand.feedback_max_age_s
        if "camera" in self.streams:
            alignment.update(
                camera_clock=self.camera_clock,
                camera_hz=runtime.camera.fps,
                image="tracked_source" if self.hoi else "nearest",
                max_offset_periods=1,
            )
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
    return {
        "object_names": template["object_names"].tolist(),
        "template_id": geometry_id(template["offsets"].astype("<i8", copy=False), template["points_local"]),
    }


def parse_object_processing(field: dict) -> tuple[dict, dict]:
    names, template = field.get("object_names"), field.get("template_id")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name.strip() for name in names)
        or len(set(names)) != len(names)
        or not isinstance(template, str)
        or not template.strip()
    ):
        raise ValueError("object_pointcloud 对象顺序或模板标识无效")
    config, repair = field.get("tracking_config"), field.get("repair_gaps")
    if not isinstance(config, dict) or not isinstance(repair, bool) or "hold_max_age_s" not in field:
        raise ValueError("object_pointcloud 跟踪配置或修复模式无效")
    return {"object_names": names, "template_id": template}, {
        "tracking_config": config,
        "hold_max_age_s": positive_number("object_pointcloud.hold_max_age_s", field["hold_max_age_s"]),
        "repair_gaps": repair,
    }


def check_observation_processing(spec: ObservationSpec, processing: dict, *, expected: dict | None = None) -> None:
    if not spec.fields:
        return
    current = _checked_fields(spec, processing)
    if expected is None:
        return
    training = _checked_fields(spec, expected)
    for name in spec.fields:
        actual, trained = current[name], training[name]
        keys = actual.keys() | trained.keys()
        changes = sorted(key for key in keys if key not in actual or key not in trained or actual[key] != trained[key])
        if changes:
            raise ValueError(f"{name} 训练和当前处理参数不一致，请核对 {', '.join(changes)}")


def _checked_fields(spec: ObservationSpec, processing: dict) -> dict[str, dict]:
    require(isinstance(processing, dict) and processing, "缺少有效的 data_processing 观测定义")
    common = None
    result = {}
    for name in spec.fields:
        field = processing.get(name)
        if not isinstance(field, dict) or field.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{name} 观测定义不完整或版本不符，请重新导出和训练")
        values = field.copy()
        alignment = values.pop("alignment", None)
        if common is None:
            require(isinstance(alignment, dict) and alignment, f"{name} 缺少 alignment")
            common = alignment
            # 所有字段共享对齐时钟，只在首个字段比较两份定义的采样周期。
            values["alignment"] = _alignment_key(spec, common)
        elif alignment != common:
            raise ValueError(f"{name} 与 {spec.fields[0]} 的 alignment 不一致")
        _check_field(name, field)
        if name in TACTILE_CHANNEL_BY_FIELD:
            # 偏置取决于每轮校准，不能据此判定两个模型的输入格式不一致。
            for key in ("calibrated", "bias_applied", "mixed"):
                values.pop(key, None)
        elif name == "point_cloud":
            values["config"] = _check_scene(field)
        result[name] = values
    return result


def _alignment_key(spec: ObservationSpec, alignment: dict) -> tuple[dict, int | None]:
    # 导出的模态可以多于模型输入。额外来源也会影响共同参考时刻。
    label = f"{', '.join(spec.fields)} alignment"
    require(ALIGNMENT_RULES.items() <= alignment.items(), f"{label} 缺少有效的对齐规则")
    joints, tactile = alignment.get("joints"), alignment.get("tactile")
    if joints not in ([], ["arm_qpos"], list(JOINT_INPUTS)) or not set(spec.joint_inputs).issubset(joints):
        raise ValueError(f"{label} 关节来源无效")
    channels = TACTILE_CHANNEL_BY_FIELD.values()
    if (
        not isinstance(tactile, list)
        or tactile != [key for key in channels if key in tactile]
        or not set(spec.tactile_fields.values()).issubset(tactile)
    ):
        raise ValueError(f"{label} 触觉来源无效")
    alignment = alignment.copy()
    arm_period_ns = None
    if joints or "arm_hz" in alignment:
        arm_period_ns = sampling_period_ns(alignment.pop("arm_hz", 0), name=f"{label}.arm_hz")
    if joints:
        positive_number(f"{label}.arm_max_age_s", alignment.get("arm_max_age_s", 0))
    if "hand_qpos" in joints or tactile:
        require(alignment.get("hand_hz") == FEEDBACK_HZ, f"{label}.hand_hz 应为 {FEEDBACK_HZ}")
        positive_number(f"{label}.hand_max_age_s", alignment.get("hand_max_age_s", 0))
    if spec.camera_clock or "camera_clock" in alignment:
        sampling_period_ns(alignment.get("camera_hz", 0), name=f"{label}.camera_hz")
        clock, image = alignment.get("camera_clock"), alignment.get("image")
        if clock not in CAMERA_CLOCKS.values() or (
            spec.camera_clock and clock not in (spec.camera_clock, "timestamp_ns")
        ):
            raise ValueError(f"{label} 相机时钟无效")
        if (
            image not in ("nearest", "tracked_source")
            or (image == "tracked_source" and (clock != "timestamp_ns" or spec.scene))
            or (spec.hoi and image != "tracked_source")
            or alignment.get("max_offset_periods") != 1
        ):
            raise ValueError(f"{label} 缺少有效的配图规则")
    return alignment, arm_period_ns


def _check_field(name: str, field: dict) -> None:
    if name in CAMERA_CLOCKS or name in TACTILE_CHANNEL_BY_FIELD:
        positive_number(f"{name}.max_age_s", field.get("max_age_s", 0))
    if name in TACTILE_CHANNEL_BY_FIELD and field.get("scale_divisor") != TACTILE_SCALE_DIVISOR:
        raise ValueError(f"{name}.scale_divisor 应为 {TACTILE_SCALE_DIVISOR}")
    if name == "hand_pointcloud":
        hand_pointcloud_shape(field)
        template = field.get("template_id")
        require(isinstance(template, str) and template.strip(), "hand_pointcloud 缺少模板标识")
    if name in ("depth", "point_cloud", "object_pointcloud") and field.get("depth_geometry") != NATIVE_RGBD:
        raise ValueError(f"{name} 缺少原生深度几何定义")
    if name in ("rgb", "depth"):
        tracked = field["alignment"].get("image") == "tracked_source"
        if field.get("source") != ("hoi_camera_sequence" if tracked else "camera_sequence"):
            raise ValueError(f"{name} 图像来源与对齐规则不符")
        require(field.get("geometry") == ("pinhole" if name == "rgb" else "color_pinhole_z"), f"{name} 图像几何无效")
    if name == "depth":
        positive_number("depth_scale_m_per_unit", field.get("depth_scale_m_per_unit", 0))
    if name == "object_pointcloud":
        parse_object_processing(field)
        require(field.get("num_points") == HOI_NUM_POINTS, f"object_pointcloud 需要 {HOI_NUM_POINTS} 个点")


def _check_scene(field: dict) -> dict:
    """检查已有采样配置时，不能用本机默认值补齐缺失的实验参数。"""
    config = field.get("config")
    if field.get("xyz_unit") != "m" or not isinstance(config, dict):
        raise ValueError("point_cloud 需要米制坐标和完整的处理配置")
    if config.get("remove_table") is False:
        # 关闭去桌面后余量不参与计算，不能从当前实验填入这个值。
        config = {**config, "table_margin_m": None}
    try:
        filters = PointCloudFilter(**{item.name: field[item.name] for item in fields(PointCloudFilter)})
        scene = PointCloudConfig(**config, filter=filters)
        if scene.remove_table:
            plane = field.get("table_plane_abcd")
            require(list(normalize_table_plane(plane)) == plane, "expected a unit table normal")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"point_cloud 处理配置无效: {exc}") from exc
    return config
