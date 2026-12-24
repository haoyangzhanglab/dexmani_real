"""生成和核对训练数据、检查点和当前观测共用的预处理定义。"""

from collections.abc import Mapping
from dataclasses import fields

import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.configs.devices.xhand import FEEDBACK_HZ
from dexmani_real.configs.io import config_values
from dexmani_real.configs.perception.pointcloud import HOI_NUM_POINTS, PointCloudConfig, PointCloudFilter
from dexmani_real.geometry.calibration import normalize_table_plane
from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.geometry.sampling import geometry_id
from dexmani_real.observations.spec import (
    ALIGNMENT_RULES,
    CAMERA_CLOCKS,
    JOINT_INPUTS,
    TACTILE_CHANNEL_BY_FIELD,
    ObservationSpec,
    hand_pointcloud_shape,
)
from dexmani_real.robots.xhand.feedback import TACTILE_SCALE_DIVISOR
from dexmani_real.utils.timing import sampling_period_ns
from dexmani_real.utils.validation import positive_number


def scene_metadata(scene: PointCloudConfig, table_plane_abcd: tuple[float, float, float, float] | None) -> dict:
    """记录场景点云实际使用的投影、裁剪、滤波和采样参数。"""
    config = config_values(scene)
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
    """从在线录制或模型元数据提取模板与跟踪设置。"""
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
    """核对当前观测的来源。提供训练配置时，两份定义须分别有效，且实际处理方式一致。"""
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
    """只比较实际影响观测的参数，保留归档原值。"""
    if not isinstance(processing, dict) or not processing:
        raise ValueError("缺少有效的 data_processing 观测定义")
    common = None
    result = {}
    for name in spec.fields:
        field = processing.get(name)
        if not isinstance(field, dict) or field.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{name} 观测定义不完整或版本不符，请重新导出和训练")
        values = field.copy()
        alignment = values.pop("alignment", None)
        if common is None:
            if not isinstance(alignment, dict) or not alignment:
                raise ValueError(f"{name} 缺少 alignment")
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
    """按整纳秒插值周期比较频率。整组字段只需解析一次共享时钟。"""
    # 导出的模态可以多于模型输入。额外来源也会影响共同参考时刻。
    label = f"{', '.join(spec.fields)} alignment"
    if not ALIGNMENT_RULES.items() <= alignment.items():
        raise ValueError(f"{label} 缺少有效的对齐规则")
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
        if alignment.get("hand_hz") != FEEDBACK_HZ:
            raise ValueError(f"{label}.hand_hz 应为 {FEEDBACK_HZ}")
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
        if not isinstance(template, str) or not template.strip():
            raise ValueError("hand_pointcloud 缺少模板标识")
    if name in ("depth", "point_cloud", "object_pointcloud") and field.get("depth_geometry") != NATIVE_RGBD:
        raise ValueError(f"{name} 缺少原生深度几何定义")
    if name in ("rgb", "depth"):
        tracked = field["alignment"].get("image") == "tracked_source"
        if field.get("source") != ("hoi_camera_sequence" if tracked else "camera_sequence"):
            raise ValueError(f"{name} 图像来源与对齐规则不符")
        if field.get("geometry") != ("pinhole" if name == "rgb" else "color_pinhole_z"):
            raise ValueError(f"{name} 图像几何无效")
    if name == "depth":
        positive_number("depth_scale_m_per_unit", field.get("depth_scale_m_per_unit", 0))
    if name == "object_pointcloud":
        parse_object_processing(field)
        if field.get("num_points") != HOI_NUM_POINTS:
            raise ValueError(f"object_pointcloud 需要 {HOI_NUM_POINTS} 个点")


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
        scene.validate()
        if scene.remove_table:
            plane = field.get("table_plane_abcd")
            if list(normalize_table_plane(plane)) != plane:
                raise ValueError("expected a unit table normal")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"point_cloud 处理配置无效: {exc}") from exc
    return config
