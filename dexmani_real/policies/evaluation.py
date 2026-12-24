"""按指定 Raw 来源读取开环对照窗口。输入可直接交给 PolicyRuntime.predict。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.datasets.training.zarr_dataset import check_training_data
from dexmani_real.policies.checkpoint import check_policy_layout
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
    check_policy_layout(policy)
    dataset = policy.evaluation_dataset(path)
    store = dataset.episode_store
    if store.source_ranges is None or store.attrs.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"开环对照需要含 Raw 来源区间的 Real v{SCHEMA_VERSION} Zarr")
    # 编码器可能裁掉颜色通道，按所选字段的原始数组检查 XYZRGB 和动作标签。
    check_training_data(
        store.data,
        store.attrs,
        store.episode_ends,
        fields=(*info.observation_fields, action),
        expected_processing=info.data_processing,
    )
    if not same_control_period(store.attrs["dt"], info.control_dt_s):
        raise ValueError(f"Zarr dt={store.attrs['dt']} differs from checkpoint control_dt_s={info.control_dt_s}")

    if "point_cloud" in info.observation_fields:
        policy.check_point_count(store.data["point_cloud"].shape[1])
    hw = policy.calibrated_rgb_hw
    if hw is not None and store.data["rgb"].shape[1:3] != hw:
        raise ValueError(f"Calibrated RGB requires (height, width)={hw}, got {store.data['rgb'].shape[1:3]}")

    # 用户可传会话中的来源名或录制身份。改名后两种标识可能指向不同的示教。
    sources = store.attrs["source_metadata"]
    matches = [name for name, source in sources.items() if source_id in (name, source["episode_id"])]
    if len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous Raw source {source_id!r}: {matches}")
    segments = {i for i, name in enumerate(store.attrs["source_episodes"]) if name == matches[0]}
    found = False
    for segment, row, observation, targets in dataset.evaluation_windows(segments):
        found = True
        yield ActionWindow(segment, store.source_ranges[segment][0] + row, observation, targets)
    if not found:
        raise ValueError(f"No usable windows for Raw source: {source_id!r}")
