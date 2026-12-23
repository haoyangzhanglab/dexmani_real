"""开环评测和真机部署共用的策略布局与处理参数校验。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from dexmani_real.configs.perception import HOI_NUM_POINTS
from dexmani_real.devices.hand.feedback import HAND_STATE_DTYPE
from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.geometry.pose import EEF_POSE_DIM
from dexmani_real.geometry.robot_model import ARM_DOF, HAND_DOF, XHAND_FINGERTIP_LINK_NAMES
from dexmani_real.perception import features
from dexmani_real.utils.validation import positive_number

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyInfo, PolicyRuntime


def check_policy_layout(policy: PolicyRuntime, *, frame_shapes: Mapping[str, tuple] | None = None) -> None:
    """部署和开环共用动作与单帧布局。分辨率、点数及对齐参数由 check_processing 核对。"""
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
        "object_pointcloud": (HOI_NUM_POINTS, 3),
        **{
            key: HAND_STATE_DTYPE[f"tactile_{channel}"].shape
            for key, channel in features.TACTILE_CHANNEL_BY_FIELD.items()
        },
    }
    fields = policy.observation_shapes
    for name, expected in fixed.items():
        if name not in fields:
            continue
        declared = fields[name]
        if declared != expected:
            raise ValueError(f"{name}: checkpoint {declared}, Real {expected}")
        # EpisodeStore 已核对策略库内置的固定字段。
        if frame_shapes is not None and name not in FIXED_OBSERVATION_SHAPES and frame_shapes[name] != expected:
            raise ValueError(f"{name}: Zarr {frame_shapes[name]}, Real {expected}")
    for name, channels in (("point_cloud", 6), ("hand_pointcloud", 3)):
        if name not in fields:
            continue
        available = channels if frame_shapes is None else min(channels, frame_shapes[name][-1])
        width = fields[name][-1]
        if width > available:
            raise ValueError(f"{name}: model requires {width} channels, got {available}")
    if frame_shapes is not None and "point_cloud" in fields:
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
        if alignment.get("image") not in ("nearest", "tracked_source") or alignment.get("max_offset_periods") != 1:
            raise ValueError(f"{label} 缺少有效的配图规则")
    for key in timing:
        if key not in alignment:
            raise ValueError(f"{label} 缺少 {key}")
        positive_number(f"{label}.{key}", alignment[key])


def check_processing(info: PolicyInfo, actual: dict) -> None:
    """两种入口只核对模型使用的字段。现场触觉校准状态由每轮准备阶段核对。"""
    training = info.data_processing
    if not training or not isinstance(training, dict) or not isinstance(actual, dict):
        raise ValueError("缺少有效的 data_processing 观测定义")
    for name in info.observation_fields:
        live, expected = actual.get(name), training.get(name)
        if not isinstance(live, dict) or "alignment" not in live or not isinstance(expected, dict):
            raise ValueError(f"{name} 观测定义不完整，请重新导出和训练")
        _check_alignment(name, live["alignment"])
        if name in ("point_cloud", "object_pointcloud") and live.get("depth_geometry") != NATIVE_RGBD:
            raise ValueError(f"{name} 缺少原生深度几何定义")
        if name == "point_cloud" and (live.get("xyz_unit") != "m" or not isinstance(live.get("config"), dict)):
            raise ValueError("point_cloud 需要米制坐标和完整的处理配置")
        if name == "object_pointcloud" and not {"object_names", "num_points", "template_id"} <= live.keys():
            raise ValueError("object_pointcloud 缺少模板信息")
        keys = live.keys() | expected.keys()
        if name in features.TACTILE_CHANNEL_BY_FIELD:
            keys -= {"calibrated", "bias_applied", "mixed"}
        changes = sorted(key for key in keys if key not in live or key not in expected or live[key] != expected[key])
        if changes:
            raise ValueError(f"{name} 训练和当前处理参数不一致，请核对 {', '.join(changes)}")
