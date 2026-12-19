"""按指定 Raw 来源读取开环对照窗口。输入可直接交给 PolicyRuntime.predict。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from dexmani_real.dataprocess import SUPERVISION_SOURCES
from dexmani_real.deploy.preflight import check_policy_layout
from dexmani_real.perception.features import ACTION_FIELDS, check_rgb_source, image_source
from dexmani_real.perception.hoi import check_object_layout
from dexmani_real.utils.timing import same_control_period

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime

WINDOW_BATCH_SIZE = 8


class ActionWindow(NamedTuple):
    segment: int  # Zarr 连续段编号
    source_row: int  # 最后一帧观测和首个标签在该 Raw 中的行号
    observation: dict[str, np.ndarray]
    targets: np.ndarray  # 只含本段内的真实行，长度可小于 future_steps


def iter_action_windows(path: str | Path, policy: PolicyRuntime, *, source_id: str) -> Iterator[ActionWindow]:
    """沿用检查点的训练窗口和首帧填充，不执行训练增强、RGB 预处理或归一化。"""
    from dexmani_policy.datasets.demonstrations import DemonstrationDataset

    info = policy.info
    action = policy.config["action_key"]
    if action not in ACTION_FIELDS:
        raise ValueError(f"No Real action labels for {action!r}")
    past = info.n_obs_steps - 1
    # 只为所有段建索引，不缓存数据、不重新划分留出集。下方只读取指定来源的批次。
    dataset = DemonstrationDataset(
        path,
        sensor_modalities=list(info.observation_fields),
        action_key=action,
        pc_dim=policy.config["policy"]["encoder"].get("pc_dim"),
        horizon=past + info.future_steps,
        n_obs_steps=info.n_obs_steps,
        n_action_steps=policy.config["n_action_steps"],  # 部署时的执行步数覆盖不能改变训练窗口。
        stream_fields=(*info.observation_fields, action),
        seed=0,
        val_episodes=0,
        max_train_episodes=None,
    )
    store = dataset.episode_store
    store.validate_task(info.task_name)
    check_policy_layout(policy, frame_shapes=store.frame_shapes)
    segments = [i for i, source in enumerate(store.episode_ids) if source == source_id]
    if not segments:
        raise ValueError(f"Unknown Raw source: {source_id!r}")
    if not same_control_period(store.attrs["dt"], info.control_dt_s):
        raise ValueError(f"Zarr dt={store.attrs['dt']} differs from checkpoint control_dt_s={info.control_dt_s}")

    hw = policy.calibrated_rgb_hw
    if hw is not None and store.frame_shapes["rgb"][:2] != hw:
        raise ValueError(f"Calibrated RGB requires (height, width)={hw}, got {store.frame_shapes['rgb'][:2]}")
    training = info.data_processing or {}
    processing = store.attrs.get("data_processing") or {}
    if "rgb" in info.observation_fields:
        expected = image_source(info.observation_fields)
        check_rgb_source(training.get("rgb", {}).get("source"), expected)
        check_rgb_source(processing.get("rgb", {}).get("source"), expected)
    if "object_pointcloud" in info.observation_fields:
        check_object_layout(training.get("object_pointcloud", {}), processing.get("object_pointcloud", {}))
    if store.frame_shapes[action] != (info.control_action_dim,):
        raise ValueError(f"{action} requires {info.control_action_dim} values, got {store.frame_shapes[action]}")
    if store.attrs["supervision"] not in SUPERVISION_SOURCES:
        raise ValueError("Open-loop targets require human or policy supervision")
    ranges = store.attrs["source_row_ranges"]
    for segment in segments:
        raw_start, raw_stop = ranges[segment]
        length = raw_stop - raw_start
        if raw_start < 0 or length != store.episode_lengths[segment]:
            raise ValueError(f"source_row_ranges disagrees with segment {segment}")
        first, stop = dataset.window_offsets[segment : segment + 2]
        for start in range(first, stop, WINDOW_BATCH_SIZE):
            indices = np.arange(start, min(start + WINDOW_BATCH_SIZE, stop))
            batch, local, _ = dataset.read_windows(indices)
            targets = batch.pop(action)
            for i, row in enumerate(local[:, past].tolist()):
                # 当前动作与最后一帧观测同拍。段尾的重复填充不参与评估。
                observation = {name: values[i] for name, values in batch.items()}
                yield ActionWindow(segment, raw_start + row, observation, targets[i, past : past + length - row])
