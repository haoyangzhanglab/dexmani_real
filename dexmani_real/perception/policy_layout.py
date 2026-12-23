"""开环评测和真机部署共用的策略布局与处理参数校验。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from dexmani_real import SCHEMA_VERSION
from dexmani_real.configs.perception import HOI_NUM_POINTS
from dexmani_real.devices.hand.feedback import HAND_STATE_DTYPE
from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.geometry.pose import EEF_POSE_DIM
from dexmani_real.geometry.robot_model import ARM_DOF, HAND_DOF, XHAND_FINGERTIP_LINK_NAMES
from dexmani_real.perception import features
from dexmani_real.perception.hoi import CLOUD_DTYPE, parse_object_processing
from dexmani_real.utils.timing import sampling_clock_ns
from dexmani_real.utils.validation import positive_number

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyInfo, PolicyRuntime


def check_policy_layout(policy: PolicyRuntime, *, frame_shapes: Mapping[str, tuple] | None = None) -> None:
    """核对检查点中的动作、帧形状及手部模板点数。开环额外核对 Zarr 布局。"""
    from dexmani_policy.common.observations import FIXED_OBSERVATION_SHAPES

    info = policy.info
    control_dim = {"joint": ARM_DOF + HAND_DOF, "eef": EEF_POSE_DIM + HAND_DOF}.get(info.action_mode)
    if control_dim is None:
        raise ValueError(f"Real does not support action_mode={info.action_mode!r}; use joint or eef")
    if info.control_action_dim != control_dim:
        raise ValueError(f"Real {info.action_mode} requires control_action_dim={control_dim}")

    key = "action" if info.action_mode == "joint" else "action_ee"
    training = info.data_processing
    if policy.action_key != key or not isinstance(training, dict) or training.get(key) != features.action_metadata(key):
        raise ValueError(f"{key} 的动作定义或提交确认条件不符，请重新导出、训练")
    if frame_shapes is not None and frame_shapes.get(key) != (control_dim,):
        raise ValueError(f"{key} requires {control_dim} values, got {frame_shapes.get(key)}")
    fixed = {
        **FIXED_OBSERVATION_SHAPES,
        "eef_pose": (EEF_POSE_DIM,),
        "fingertip_xyz": (len(XHAND_FINGERTIP_LINK_NAMES), 3),
        "object_pointcloud": CLOUD_DTYPE["object_pointcloud"].shape,
        **{
            key: HAND_STATE_DTYPE[f"tactile_{channel}"].shape
            for key, channel in features.TACTILE_CHANNEL_BY_FIELD.items()
        },
    }
    fields = policy.observation_shapes
    if "hand_pointcloud" in fields:
        fixed["hand_pointcloud"] = features.hand_pointcloud_shape(training.get("hand_pointcloud"))
    for name, expected in fixed.items():
        if name not in fields:
            continue
        declared = fields[name]
        if declared != expected:
            raise ValueError(f"{name}: checkpoint {declared}, Real {expected}")
        # EpisodeStore 已核对策略库内置的固定字段。
        if frame_shapes is not None and name not in FIXED_OBSERVATION_SHAPES and frame_shapes[name] != expected:
            raise ValueError(f"{name}: Zarr {frame_shapes[name]}, Real {expected}")
    if "point_cloud" in fields:
        available = 6 if frame_shapes is None else min(6, frame_shapes["point_cloud"][-1])
        width = fields["point_cloud"][-1]
        if width > available:
            raise ValueError(f"point_cloud: model requires {width} channels, got {available}")
        if frame_shapes is not None:
            policy.check_point_count(frame_shapes["point_cloud"][0])


def _check_alignment(name: str, alignment: object) -> None:
    """检查点和 Zarr 可能来自同一次错误导出。先核对来源，再比较两边的参数。"""
    label = f"{name} alignment"
    if not isinstance(alignment, dict) or not features.ALIGNMENT_RULES.items() <= alignment.items():
        raise ValueError(f"{label} 缺少有效的对齐规则")
    joints, tactile = alignment.get("joints"), alignment.get("tactile")
    # 允许导出时另有模态参与对齐，例如仅用末端姿态的模型可以读取完整臂手数据集。
    if joints not in ([], ["arm_qpos"], list(features.JOINT_INPUTS)):
        raise ValueError(f"{label} 关节来源无效")
    if not set(features.required_joints((name,))).issubset(joints):
        raise ValueError(f"{label} 缺少关节来源")
    channels = features.TACTILE_CHANNEL_BY_FIELD.values()
    if not isinstance(tactile, list) or tactile != [key for key in channels if key in tactile]:
        raise ValueError(f"{label} 触觉来源无效")
    if name in features.TACTILE_CHANNEL_BY_FIELD and features.TACTILE_CHANNEL_BY_FIELD[name] not in tactile:
        raise ValueError(f"{label} 缺少触觉来源")
    timing = ["arm_hz", "arm_max_age_s"] if joints else []
    if "hand_qpos" in joints or tactile:
        timing.extend(("hand_hz", "hand_max_age_s"))
    if name in features.CAMERA_CLOCKS:
        timing.append("camera_hz")
        if alignment.get("camera_clock") not in (features.CAMERA_CLOCKS[name], "timestamp_ns"):
            raise ValueError(f"{label} 相机时钟无效")
        image = alignment.get("image")
        if (
            image not in ("nearest", "tracked_source")
            or (name == "object_pointcloud" and image != "tracked_source")
            or (name == "point_cloud" and image != "nearest")
            or alignment.get("max_offset_periods") != 1
        ):
            raise ValueError(f"{label} 缺少有效的配图规则")
    for key in timing:
        if key not in alignment:
            raise ValueError(f"{label} 缺少 {key}")
        positive_number(f"{label}.{key}", alignment[key])


def _effective(field: dict) -> dict:
    # 只规范化比较副本，保留归档中的原始配置。
    values = field.copy()
    alignment = values["alignment"].copy()
    if "arm_hz" in alignment:
        alignment["arm_hz"] = sampling_clock_ns(alignment["arm_hz"])
    values["alignment"] = alignment
    config = values.get("config")
    if isinstance(config, dict) and config.get("remove_table") is False:
        values["config"] = {k: v for k, v in config.items() if k != "table_margin_m"}
    return values


def check_processing(info: PolicyInfo, actual: dict) -> None:
    """两种入口只核对模型使用的字段。现场触觉校准状态由每轮准备阶段核对。"""
    training = info.data_processing
    if not training or not isinstance(training, dict) or not isinstance(actual, dict):
        raise ValueError("缺少有效的 data_processing 观测定义")
    for name in info.observation_fields:
        live, expected = actual.get(name), training.get(name)
        if not isinstance(live, dict) or "alignment" not in live or not isinstance(expected, dict):
            raise ValueError(f"{name} 观测定义不完整，请重新导出和训练")
        if live.get("schema_version") != SCHEMA_VERSION or expected.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{name} 旧版处理参数，请重新导出和训练")
        _check_alignment(name, live["alignment"])
        _check_alignment(name, expected.get("alignment"))
        if name == "hand_pointcloud" and not live.get("template_id"):
            raise ValueError("hand_pointcloud 缺少模板标识")
        if name == "depth":
            positive_number("depth_scale_m_per_unit", live.get("depth_scale_m_per_unit", 0))
        live, expected = _effective(live), _effective(expected)
        if name in ("point_cloud", "object_pointcloud") and live.get("depth_geometry") != NATIVE_RGBD:
            raise ValueError(f"{name} 缺少原生深度几何定义")
        if name == "point_cloud" and (live.get("xyz_unit") != "m" or not isinstance(live.get("config"), dict)):
            raise ValueError("point_cloud 需要米制坐标和完整的处理配置")
        if name == "object_pointcloud":
            for field in (live, expected):
                parse_object_processing(field)
                if field.get("num_points") != HOI_NUM_POINTS:
                    raise ValueError(f"object_pointcloud 需要 {HOI_NUM_POINTS} 个点")
                positive_number("object_pointcloud.max_age_s", field.get("max_age_s", 0))
        keys = live.keys() | expected.keys()
        if name in features.TACTILE_CHANNEL_BY_FIELD:
            keys -= {"calibrated", "bias_applied", "mixed"}
        changes = sorted(key for key in keys if key not in live or key not in expected or live[key] != expected[key])
        if changes:
            raise ValueError(f"{name} 训练和当前处理参数不一致，请核对 {', '.join(changes)}")
