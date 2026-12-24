"""训练段和原始示教行的对应关系。核对元数据时无需解码图像和点云。"""

from __future__ import annotations

import logging
import math
from collections.abc import Collection
from pathlib import Path

import numpy as np
import zarr

from dexmani_real import SCHEMA_VERSION
from dexmani_real.actions import ACTION_DIMS, ACTION_FIELDS, TRAINING_ACTION_SEMANTICS, action_metadata
from dexmani_real.configs.real import XYZRGB_DIM
from dexmani_real.datasets.raw.recorder import discover_episode_dirs
from dexmani_real.datasets.raw.schema import RawDataError, interruption_reason
from dexmani_real.kinematics import robot_model
from dexmani_real.observations.spec import (
    FIXED_OBSERVATION_SHAPES,
    OBSERVATION_FIELDS,
    ObservationSpec,
    check_observation_processing,
    hand_pointcloud_shape,
)
from dexmani_real.utils import require
from dexmani_real.utils.timing import positive_number, same_control_period

logger = logging.getLogger(__name__)

# 固定导出顺序，避免命令行参数顺序影响数据清单。模型输入顺序由检查点决定。
FEATURE_FIELDS = ("joint_state", *ACTION_FIELDS, *(k for k in OBSERVATION_FIELDS if k != "joint_state"))
FIELD_PRESETS = {
    "dp": ("joint_state", "rgb", "action"),
    "dp3": ("joint_state", "point_cloud", "action"),
    "flowmatch": ("joint_state", "point_cloud", "action", "rgb", "camera_intrinsic", "camera_extrinsic"),
    "cordvip": ("joint_state", "hand_pointcloud", "object_pointcloud", "action"),
}

SUPERVISION_SOURCES = {
    "human": {"teleop": b"teleop", "dagger_intervention": b"expert"},
    "policy": {"policy_rollout": b"policy"},
}


def select_episodes(source, *, sessions=(), include=None, exclude=()):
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
    require(selected, "export has no selected episodes")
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
    def __init__(self, fields: Collection[str]):
        selected = set(fields)
        if not selected or not selected.issubset(FEATURE_FIELDS):
            raise ValueError(f"fields must be nonempty and selected from {FEATURE_FIELDS}")
        self.names = tuple(name for name in FEATURE_FIELDS if name in selected)
        self.actions = tuple(name for name in ACTION_FIELDS if name in selected)
        self.observations = ObservationSpec(tuple(name for name in OBSERVATION_FIELDS if name in selected))


def resolve_fields(fields=None, *, preset=None, repaired_hoi=False, reviewed_prefixes=None) -> TrainingFields:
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


def select_training_rows(reader, source, *, supervision, reviewed_stop):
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


STORAGE_CHUNK_BYTES = 1024 * 1024
STORAGE_CHUNK_MAX_ROWS = 128

CANONICAL_FORMAT = "dexmani.real.canonical"


def check_compatibility(root, arrays, camera, hz, task_label):
    attrs = root.attrs
    if task_label != attrs["task_name"] or not same_control_period(1 / hz, attrs["dt"]):
        raise RawDataError("task_label or dt mismatch")
    if "depth" in arrays and not math.isclose(
        camera.require_depth().scale_m, attrs["depth_scale_m_per_unit"], rel_tol=1e-6
    ):
        raise RawDataError("depth_scale_m_per_unit must be uniform")
    for name in arrays.keys() & {"rgb", "depth"}:
        if arrays[name].shape[1:3] != (camera.color.height, camera.color.width):
            raise RawDataError(f"inconsistent {name} shape")


def create_store(staging, block, camera, reader):
    root = zarr.group(store=zarr.DirectoryStore(str(staging)), overwrite=True)
    attrs = {
        "format": CANONICAL_FORMAT,
        "schema_version": SCHEMA_VERSION,
        "dt": 1.0 / reader.control_hz,
        "task_name": reader.task_label,
        "action_space": "joint",
    }
    if block.keys() & ACTION_FIELDS:
        attrs.update(TRAINING_ACTION_SEMANTICS)
    if "fingertip_xyz" in block:
        attrs["fingertip_link_names"] = list(robot_model.XHAND_FINGERTIP_LINK_NAMES)
    if block.keys() & {"rgb", "depth"}:
        attrs["image_geometry"] = "pinhole"
    if "depth" in block:
        attrs["depth_scale_m_per_unit"] = camera.require_depth().scale_m
    root.attrs.update(attrs)
    data = root.create_group("data")
    arrays = {}
    compressor = zarr.get_codec({"id": "zstd", "level": 3})
    for name, values in block.items():
        shape = values.shape[1:]
        row_bytes = values.nbytes // len(values)
        chunk_rows = max(1, min(STORAGE_CHUNK_MAX_ROWS, STORAGE_CHUNK_BYTES // row_bytes))
        arrays[name] = data.create_dataset(
            name, shape=(0, *shape), chunks=(chunk_rows, *shape), dtype=values.dtype, compressor=compressor
        )

    return root, arrays


def open_real_zarr(path: str | Path):
    root = zarr.open_group(str(Path(path).expanduser()), mode="r")
    if root.attrs.get("format") != CANONICAL_FORMAT or root.attrs.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path} 需要 Real v{SCHEMA_VERSION} Zarr")
    return root


def _check_sources(sources: dict, attrs: dict) -> tuple[set[str], dict[str, int]]:
    held = attrs.get("holdout_ids", [])
    reviewed = attrs.get("reviewed_prefixes", {})
    if not isinstance(reviewed, dict) or reviewed.keys() - sources.keys():
        raise ValueError("reviewed_prefixes must identify selected sources")
    ids, limits = set(), {}
    for name, source in sources.items():
        uid = source.get("episode_id") if isinstance(source, dict) else None
        if not isinstance(uid, str) or not uid or uid in ids:
            raise ValueError(f"{name}: invalid or duplicate Raw episode_id")
        ids.add(uid)
        try:
            limits[name] = reviewed_row_limit(source, reviewed.get(name))
        except KeyError as exc:
            raise ValueError(f"{name}: missing Raw source metadata {exc}") from exc
    if not isinstance(held, list) or not all(isinstance(uid, str) and uid for uid in held):
        raise ValueError("holdout_ids must be a list of Raw episode IDs")
    if ids.intersection(held):
        raise ValueError("training set contains a holdout episode")
    return ids, limits


def _check_segments(attrs: dict, ends: np.ndarray | zarr.Array) -> tuple[int, set[str]]:
    if not isinstance(ends, (np.ndarray, zarr.Array)) or ends.ndim != 1 or not len(ends) or ends.dtype.kind not in "iu":
        raise ValueError("episode_ends must be a nonempty integer vector")
    sources = attrs.get("source_metadata")
    names = attrs.get("source_episodes")
    ranges = attrs.get("source_row_ranges")
    if not isinstance(sources, dict) or not isinstance(names, list) or len(names) != len(ends):
        raise ValueError("source_episodes must identify the Raw source of every segment")
    if not isinstance(ranges, list) or len(ranges) != len(ends):
        raise ValueError("source_row_ranges must contain one interval per segment")

    ids, limits = _check_sources(sources, attrs)
    offset = 0
    last_stop: dict[str, int] = {}
    for i, (name, span, end) in enumerate(zip(names, ranges, ends[:].tolist(), strict=True)):
        if end <= offset:
            raise ValueError(f"episode_ends[{i}] must be positive and strictly increasing")
        require(isinstance(name, str) and name in sources, f"source_episodes[{i}] has no source_metadata")
        if not isinstance(span, list) or len(span) != 2 or not all(type(x) is int for x in span):
            raise ValueError(f"source_row_ranges[{i}] must be an integer pair")
        start, stop = span
        if not last_stop.get(name, 0) <= start < stop <= limits[name] or stop - start != end - offset:
            raise ValueError(f"source_row_ranges[{i}] disagrees with {name} or episode_ends")
        offset, last_stop[name] = end, stop
    require(last_stop.keys() == sources.keys(), "source_metadata includes an unused Raw source")
    return offset, ids


def holdout_ids(path: str | Path) -> set[str]:
    """按整轮身份排除所有别名和分段，避免同一次示教流入训练集。"""
    root = open_real_zarr(path)
    _, ids = _check_segments(root.attrs.asdict(), root.get("meta/episode_ends"))
    return ids


def _check_supervision(attrs: dict, actions: tuple[str, ...], processing: dict) -> None:
    """监督来源和动作提交条件按整份训练集声明。两种标签可以共用同一组已确认目标。"""
    supervision = attrs.get("supervision")
    if not isinstance(supervision, str) or supervision not in SUPERVISION_SOURCES:
        raise ValueError("action labels require human or policy supervision")
    for source_id, source in attrs["source_metadata"].items():
        collection = source.get("collection_source")
        if not isinstance(collection, str) or collection not in SUPERVISION_SOURCES[supervision]:
            raise ValueError(f"{source_id} is outside {supervision} supervision")
    if any(attrs.get(k) != v for k, v in TRAINING_ACTION_SEMANTICS.items()):
        raise ValueError("inconsistent action semantics")
    for name in actions:
        require(processing.get(name) == action_metadata(name), f"{name}: inconsistent action semantics")


def _check_observation(attrs: dict, name: str, array: zarr.Array, spec: dict) -> None:
    """图像和点云大小取决于实际采集和采样设置，不能用当前机器的默认配置推断。"""
    shape = array.shape[1:]
    if name in ("rgb", "depth"):
        if attrs.get("image_geometry") != "pinhole" or len(shape) < 2 or min(shape[:2]) <= 0:
            raise ValueError(f"{name}: expected a nonempty pinhole image")
        if name == "rgb":
            if array.dtype != np.uint8 or shape[2:] != (3,) or spec.get("size") != list(shape[:2]):
                raise ValueError("rgb: expected uint8 HWC matching the recorded size")
        else:
            scale = positive_number("depth_scale_m_per_unit", attrs.get("depth_scale_m_per_unit"))
            if len(shape) != 2 or array.dtype != np.uint16 or spec.get("depth_scale_m_per_unit") != scale:
                raise ValueError("depth: expected uint16 color-camera Z with the recorded depth scale")
        return

    expected: tuple[int, ...]
    if name == "hand_pointcloud":
        expected = hand_pointcloud_shape(spec)
    elif name == "point_cloud":
        expected = (spec["config"]["num_points"], XYZRGB_DIM)
    else:
        expected = FIXED_OBSERVATION_SHAPES[name]
    if name == "fingertip_xyz" and attrs.get("fingertip_link_names") != list(robot_model.XHAND_FINGERTIP_LINK_NAMES):
        raise ValueError("fingertip_xyz: fingertip link order differs from XHand")
    if shape != expected or array.dtype != np.float32:
        raise ValueError(f"{name}: Zarr {shape} {array.dtype}, Real {expected} float32")


def check_training_data(data, attrs, episode_ends, selected: TrainingFields, *, expected_processing=None):
    """开环评估直接检查模型实际打开的数组和分段，避免重新打开路径后读到另一份数据。"""
    frames, _ = _check_segments(attrs, episode_ends)
    positive_number("dt", attrs.get("dt"))
    processing = attrs.get("data_processing")
    if not isinstance(data, (zarr.Group, dict)) or not isinstance(processing, dict) or not processing:
        raise ValueError("Real Zarr 缺少 data 或 data_processing")
    if selected.actions:
        _check_supervision(attrs, selected.actions, processing)
    check_observation_processing(selected.observations, processing, expected=expected_processing)
    for name in selected.names:
        array = data.get(name)
        if not isinstance(array, zarr.Array) or not array.ndim:
            raise ValueError(f"{name} 缺少数据数组")
        if array.shape[0] != frames:
            raise ValueError(f"{name}: expected {frames} frames from episode_ends, got {array.shape}")
        if name in selected.actions:
            if array.shape[1:] != (ACTION_DIMS[name],) or array.dtype != np.float32:
                raise ValueError(f"{name}: expected {ACTION_DIMS[name]} float32 values per frame")
        else:
            _check_observation(attrs, name, array, processing[name])
    if selected.observations.rgb and selected.observations.depth and data["rgb"].shape[1:3] != data["depth"].shape[1:]:
        raise ValueError("rgb and depth must use the same color camera grid")
