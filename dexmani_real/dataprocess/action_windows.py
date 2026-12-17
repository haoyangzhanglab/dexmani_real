"""按指定 Raw 来源读取开环对照窗口。输入可直接交给 PolicyRuntime.predict。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from dexmani_real.utils.timing import same_control_period

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyInfo

WINDOW_BATCH_SIZE = 8


class ActionWindow(NamedTuple):
    segment: int  # Zarr 连续段编号
    source_row: int  # 最后一帧观测和首个标签在该 Raw 中的行号
    observation: dict[str, np.ndarray]
    targets: np.ndarray  # 只含本段内的真实行，长度可小于 future_steps
    submitted: np.ndarray  # False 表示本拍沿用上一目标


def iter_action_windows(path: str | Path, info: PolicyInfo, *, source_id: str) -> Iterator[ActionWindow]:
    """沿用检查点的训练窗口和首帧填充，不执行训练增强、RGB 预处理或归一化。"""
    from dexmani_policy.datasets.episode_store import EpisodeStore
    from dexmani_policy.datasets.sampler import SequenceSampler

    action = {"joint": "action", "eef": "action_ee"}.get(info.action_mode)
    if action is None:
        raise ValueError(f"No Real action labels for {info.action_mode!r}")
    store = EpisodeStore(path, keys=(*info.observation_fields, action))
    selected = np.asarray(store.episode_groups) == source_id
    segments = np.flatnonzero(selected)
    if not len(segments):
        raise ValueError(f"Unknown Raw source: {source_id!r}")
    if not same_control_period(store.attrs["dt"], info.control_dt_s):
        raise ValueError(f"Zarr dt={store.attrs['dt']} differs from checkpoint control_dt_s={info.control_dt_s}")

    past = info.n_obs_steps - 1
    sampler = SequenceSampler(
        store,
        sequence_length=past + info.future_steps,
        pad_before=past,
        pad_after=info.n_action_steps - 1,
        episode_mask=selected,
        field_horizons=dict.fromkeys(info.observation_fields, info.n_obs_steps),
    )
    flags = store.meta.get("action_submitted")
    if flags is None or flags.dtype != np.bool_ or flags.shape != (store.episode_ends[-1],):
        raise ValueError(
            "Expected one boolean per row in meta/action_submitted. Re-export from Raw with submission timestamps."
        )
    # 只加载指定来源的提交标记。每个来源的连续段在导出时相邻存放。
    offset = int(sampler.episode_starts[segments[0]])
    submitted = flags[offset : store.episode_ends[segments[-1]]]
    submitted.flags.writeable = False  # 相邻窗口共享标记。
    ranges = store.attrs["source_row_ranges"]
    # 批量读取可以跨段。pad_before=past 让每段的第一个标签正好落在本段首行。
    indices = range(len(sampler))
    samples = (
        sample
        for start in indices[::WINDOW_BATCH_SIZE]
        for sample in sampler.sample_batch(list(indices[start : start + WINDOW_BATCH_SIZE]))
    )
    for segment in segments.tolist():
        start = sampler.episode_starts[segment] - offset
        mask = submitted[start : store.episode_ends[segment] - offset]
        raw_start = ranges[segment][0]
        for row in range(sampler.window_counts[segment]):
            sample = next(samples)
            window_mask = mask[row : row + info.future_steps]
            targets = sample.pop(action)[past : past + len(window_mask)]
            yield ActionWindow(segment, raw_start + row, sample, targets, window_mask)
