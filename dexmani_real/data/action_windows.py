"""按指定 Raw 来源读取开环对照窗口。输入可直接交给 PolicyRuntime.predict。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.data import SUPERVISION_SOURCES
from dexmani_real.perception.features import ACTION_FIELDS
from dexmani_real.perception.policy_layout import check_policy_layout, check_processing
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
    if store.source_ranges is None or store.attrs.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"开环对照需要含 Raw 来源区间的 Real v{SCHEMA_VERSION} Zarr")
    # Policy 的 frame_shapes 可能已按编码器裁掉通道。先核对文件中的原始布局。
    shapes = {name: array.shape[1:] for name, array in store.data.items()}
    check_policy_layout(policy, frame_shapes=shapes)
    if not same_control_period(store.attrs["dt"], info.control_dt_s):
        raise ValueError(f"Zarr dt={store.attrs['dt']} differs from checkpoint control_dt_s={info.control_dt_s}")

    hw = policy.calibrated_rgb_hw
    if hw is not None and shapes["rgb"][:2] != hw:
        raise ValueError(f"Calibrated RGB requires (height, width)={hw}, got {shapes['rgb'][:2]}")
    processing = store.attrs.get("data_processing")
    check_processing(info, processing)
    if processing.get(action) != (info.data_processing or {}).get(action):
        raise ValueError(f"Zarr {action} metadata differs from checkpoint")
    if store.attrs.get("supervision") not in SUPERVISION_SOURCES:
        raise ValueError("Open-loop targets require human or policy supervision")
    segments = {i for i, name in enumerate(store.attrs["source_episodes"]) if source_id in (name, store.episode_ids[i])}
    found = False
    for segment, row, observation, targets in dataset.evaluation_windows(segments):
        found = True
        yield ActionWindow(segment, store.source_ranges[segment][0] + row, observation, targets)
    if not found:
        raise ValueError(f"Unknown Raw source or no usable windows: {source_id!r}")
