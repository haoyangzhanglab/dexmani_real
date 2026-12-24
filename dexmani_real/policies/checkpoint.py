"""开环评测和真机部署共用的策略布局与处理参数校验。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dexmani_real.actions import ACTION_BY_MODE, ACTION_DIMS, action_metadata
from dexmani_real.configs.perception.pointcloud import XYZRGB_DIM
from dexmani_real.observations import spec

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime


def check_policy_layout(policy: PolicyRuntime) -> None:
    """在线和开环共用的模型约束。训练集自身的字段布局由读取方核对。"""

    info = policy.info
    key = ACTION_BY_MODE.get(info.action_mode)
    if key is None:
        raise ValueError(f"Real does not support action_mode={info.action_mode!r}; use joint or eef")
    control_dim = ACTION_DIMS[key]
    if info.control_action_dim != control_dim:
        raise ValueError(f"Real {info.action_mode} requires control_action_dim={control_dim}")

    training = info.data_processing
    if policy.action_key != key or not isinstance(training, dict) or training.get(key) != action_metadata(key):
        raise ValueError(f"{key} 的动作定义或提交确认条件不符，请重新导出、训练")
    fixed = spec.FIXED_OBSERVATION_SHAPES.copy()
    fields = policy.observation_shapes
    if "hand_pointcloud" in fields:
        fixed["hand_pointcloud"] = spec.hand_pointcloud_shape(training.get("hand_pointcloud"))
    for name, expected in fixed.items():
        if name not in fields:
            continue
        declared = fields[name]
        if declared != expected:
            raise ValueError(f"{name}: checkpoint {declared}, Real {expected}")
    if "point_cloud" in fields:
        shape = fields["point_cloud"]
        if len(shape) != 2 or shape[-1] not in (3, XYZRGB_DIM):
            raise ValueError(f"point_cloud: expected (N, 3) XYZ or (N, {XYZRGB_DIM}) XYZRGB, got {shape}")
