"""确定导出的字段、Raw 来源与监督控制权，保留剔除原因。"""

from __future__ import annotations

import logging
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.actions import ACTION_FIELDS
from dexmani_real.datasets.raw.files import discover_episode_dirs
from dexmani_real.datasets.raw.schema import RawDataError, interruption_reason
from dexmani_real.observations.spec import OBSERVATION_FIELDS, ObservationSpec

if TYPE_CHECKING:
    from dexmani_real.datasets.raw.reader import RawEpisodeReader

logger = logging.getLogger(__name__)

# 固定导出顺序，避免命令行参数顺序影响数据清单。模型输入顺序由检查点决定。
FEATURE_FIELDS = ("joint_state", *ACTION_FIELDS, *(k for k in OBSERVATION_FIELDS if k != "joint_state"))
JOINT_FIELDS = ("joint_state", "point_cloud", "action")
SEMANTIC_FIELDS = (*JOINT_FIELDS, "rgb", "camera_intrinsic", "camera_extrinsic")
FIELD_PRESETS = {
    "dp": ("joint_state", "rgb", "action"),
    "dp3": JOINT_FIELDS,
    "maniflow": JOINT_FIELDS,
    "flowmatch": SEMANTIC_FIELDS,
    "sat": SEMANTIC_FIELDS,
    "dqrise": SEMANTIC_FIELDS,
    "cordvip": ("joint_state", "hand_pointcloud", "object_pointcloud", "action"),
}

SUPERVISION_SOURCES = {
    "human": {"teleop": b"teleop", "dagger_intervention": b"expert"},
    "policy": {"policy_rollout": b"policy"},
}


def select_episodes(source, *, sessions=(), include=None, exclude=()):
    """以整条 Raw 筛选。基础示范在前，追加会话不改变已有来源 ID。"""
    if include is not None and exclude:
        raise ValueError("choose either --include or --exclude")
    episodes = {} if source is None else {p.name: p for p in discover_episode_dirs(source)}
    names = set()
    for name, root in sessions:
        if not name.strip() or name in (".", "..") or "/" in name or "\0" in name or name in names:
            raise ValueError(f"invalid or duplicate session name: {name!r}")
        names.add(name)
        for episode in discover_episode_dirs(root):
            episodes[f"{name}/{episode.name}"] = episode
    requested = set(include if include is not None else exclude)
    unknown = requested - episodes.keys()
    if unknown:
        raise ValueError(f"unknown source ID(s): {sorted(unknown)}")
    excluded = episodes.keys() - requested if include is not None else requested
    selected = {key: path for key, path in episodes.items() if key not in excluded}
    if not selected:
        raise ValueError("export has no selected episodes")
    entries: dict[Path, str] = {}
    # 仅排除一个别名也会把留出示范带回训练集。两个别名都没选时无影响。
    for source_id, episode in episodes.items():
        resolved = episode.resolve()
        other = entries.get(resolved)
        if other is not None and (source_id in selected or other in selected):
            raise ValueError(f"duplicate Raw directory: {other} and {source_id}")
        entries[resolved] = source_id
    return selected, excluded


class TrainingFields:
    """动作只决定监督来源。观测决定哪些传感器参与时间对齐。"""

    def __init__(self, fields: Collection[str]):
        selected = set(fields)
        if not selected or not selected.issubset(FEATURE_FIELDS):
            raise ValueError(f"fields must be nonempty and selected from {FEATURE_FIELDS}")
        self.names = tuple(name for name in FEATURE_FIELDS if name in selected)
        self.actions = tuple(name for name in ACTION_FIELDS if name in selected)
        self.observations = ObservationSpec(tuple(name for name in OBSERVATION_FIELDS if name in selected))


def resolve_fields(fields=None, *, preset=None, repaired_hoi=False, reviewed_prefixes=None) -> TrainingFields:
    """预览和导出都先固定字段及配图方式，不依赖本地的示教、标注或模型。"""
    if fields is None:
        preset = "dp3" if preset is None else preset
        if preset not in FIELD_PRESETS:
            raise ValueError(f"unknown export preset: {preset!r}")
        fields = FIELD_PRESETS[preset]
    elif preset is not None:
        raise ValueError("choose either fields or preset")
    selected = TrainingFields(fields)
    if repaired_hoi and not selected.observations.hoi:
        raise ValueError("--repaired-hoi requires object_pointcloud")
    if reviewed_prefixes and repaired_hoi:
        raise ValueError("--repaired-hoi can use frames outside --reviewed-prefix")
    return selected


def select_training_rows(
    reader: RawEpisodeReader, source: dict, *, supervision: str | None, reviewed_stop: int | None
) -> np.ndarray:
    """逐拍记录拒绝原因。空串代表候选，观测对齐和点云过滤还可继续剔除。

    不导出动作时，普通示教不依赖动作回执。DAgger 仍须锁定专家实际控制的区间，
    否则会把策略走过的状态当作人工示范。
    """
    collection = source["collection_source"]
    dagger = collection == "dagger_intervention"
    owner = None
    if supervision is not None:
        owner = SUPERVISION_SOURCES[supervision].get(collection)
        if owner is None:
            raise RawDataError(f"{collection} is outside --supervision {supervision}")
    elif dagger:
        owner = SUPERVISION_SOURCES["human"][collection]

    stop = reviewed_row_limit(source, reviewed_stop)
    if owner is None:
        reasons = np.full(reader.num_ticks, "", "U48")
    else:
        reasons = reader.rejection.copy()
        reasons[(reasons == "") & (reader.actions["kind"] == b"resend")] = "resend"
        reasons[(reasons == "") & (reader.actions["source"] != owner)] = "other_owner"
        if reader.hand_enabled:
            affected, source["unassigned_warnings"] = reader.warning_audit
            source["overcurrent_actions"] = int(affected.sum())
    reasons[stop:] = "outside_prefix"
    if dagger:
        # 统计控制权占比，分母包括未对齐成功的拍，避免更改相机模态影响专家占比。
        source["expert_ratio"] = float(np.mean(reasons == ""))
        logger.info("人工确认新动作占整轮 %.1f%%", 100 * source["expert_ratio"])
    return reasons


def reviewed_row_limit(source: dict, stop: int | None) -> int:
    """筛选和复用数据时都不能跨过人工复核范围或已知的失败命令。"""
    length = source.get("raw_ticks")
    if type(length) is not int or length < 1:
        raise ValueError("raw_ticks must be a positive integer")
    if issue := interruption_reason(source):
        if stop is None:
            raise RawDataError(f"{issue}. Review the complete prefix before selecting it")
        if type(stop) is not int or not 0 < stop <= length:
            raise ValueError("reviewed prefix must end within the recording")
        if source["has_submission_failure_report"] and (
            type(source.get("failure_tick")) is not int or stop > source["failure_tick"]
        ):
            raise RawDataError("reviewed prefix crosses a failed submission")
        return stop
    if stop is not None:
        raise ValueError(f"{source['episode_id']}: reviewed prefix requires an interrupted recording")
    return length
