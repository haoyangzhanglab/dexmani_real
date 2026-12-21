"""按指定 Raw 来源读取开环对照窗口。输入可直接交给 PolicyRuntime.predict。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from dexmani_real.dataprocess import SUPERVISION_SOURCES
from dexmani_real.deploy.preflight import check_depth_geometry, check_policy_layout
from dexmani_real.perception.features import ACTION_FIELDS, check_rgb_source
from dexmani_real.perception.hoi import check_object_layout
from dexmani_real.utils.timing import same_control_period

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime


class ActionWindow(NamedTuple):
    segment: int  # Zarr 连续段编号
    source_row: int  # 最后一帧观测和首个标签在该 Raw 中的行号
    observation: dict[str, np.ndarray]
    targets: np.ndarray  # 只含本段内的真实行，长度可小于 future_steps


def iter_action_windows(path: str | Path, policy: PolicyRuntime, *, source_id: str) -> Iterator[ActionWindow]:
    """沿用检查点的训练窗口和首帧填充，不执行训练增强、RGB 预处理或归一化。"""
    info = policy.info
    action = policy.action_key
    if action not in ACTION_FIELDS:
        raise ValueError(f"No Real action labels for {action!r}")
    dataset = policy.evaluation_dataset(path)
    store = dataset.episode_store
    check_policy_layout(policy, frame_shapes=store.frame_shapes)
    if not same_control_period(store.attrs["dt"], info.control_dt_s):
        raise ValueError(f"Zarr dt={store.attrs['dt']} differs from checkpoint control_dt_s={info.control_dt_s}")

    hw = policy.calibrated_rgb_hw
    if hw is not None and store.frame_shapes["rgb"][:2] != hw:
        raise ValueError(f"Calibrated RGB requires (height, width)={hw}, got {store.frame_shapes['rgb'][:2]}")
    training = info.data_processing or {}
    processing = store.attrs.get("data_processing") or {}
    check_depth_geometry(info.observation_fields, processing, source="Zarr")
    if "rgb" in info.observation_fields:
        check_rgb_source(training.get("rgb", {}).get("source"), processing["rgb"]["source"])
    if "object_pointcloud" in info.observation_fields:
        check_object_layout(training.get("object_pointcloud", {}), processing.get("object_pointcloud", {}))
    if store.frame_shapes[action] != (info.control_action_dim,):
        raise ValueError(f"{action} requires {info.control_action_dim} values, got {store.frame_shapes[action]}")
    if store.attrs["supervision"] not in SUPERVISION_SOURCES:
        raise ValueError("Open-loop targets require human or policy supervision")
    segments = {i for i, name in enumerate(store.attrs["source_episodes"]) if source_id in (name, store.episode_ids[i])}
    found = False
    for segment, row, observation, targets in dataset.evaluation_windows(segments):
        found = True
        yield ActionWindow(segment, store.source_ranges[segment][0] + row, observation, targets)
    if not found:
        raise ValueError(f"Unknown Raw source or no usable windows: {source_id!r}")
