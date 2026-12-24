"""训练段和原始示教行的对应关系。核对元数据时无需解码图像和点云。"""

import math
from collections.abc import Collection
from pathlib import Path

import numpy as np
import zarr

from dexmani_real import SCHEMA_VERSION
from dexmani_real.actions import ACTION_DIMS, ACTION_FIELDS, TRAINING_ACTION_SEMANTICS, action_metadata
from dexmani_real.configs.perception.pointcloud import XYZRGB_DIM
from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.datasets.training.selection import (
    FEATURE_FIELDS,
    SUPERVISION_SOURCES,
    TrainingFields,
    reviewed_row_limit,
)
from dexmani_real.kinematics import robot_model
from dexmani_real.observations.processing import check_observation_processing
from dexmani_real.observations.spec import FIXED_OBSERVATION_SHAPES, hand_pointcloud_shape
from dexmani_real.utils.timing import same_control_period
from dexmani_real.utils.validation import positive_number

STORAGE_CHUNK_BYTES = 1024 * 1024
STORAGE_CHUNK_MAX_ROWS = 128

CANONICAL_FORMAT = "dexmani.real.canonical"


def check_compatibility(root, arrays, camera, hz, task_label):
    """读取大数组前排除任务、周期、深度尺度或分辨率不一致的 Raw。"""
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


def create_store(staging, block, length, camera, control_hz, task_name):
    """直接使用首批特征的形状和类型，按时间轴分块。"""
    root = zarr.group(store=zarr.DirectoryStore(str(staging)), overwrite=True)
    attrs = {
        "format": CANONICAL_FORMAT,
        "schema_version": SCHEMA_VERSION,
        "dt": 1.0 / control_hz,
        "task_name": task_name,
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
            name, shape=(length, *shape), chunks=(chunk_rows, *shape), dtype=values.dtype, compressor=compressor
        )

    return root, arrays


def resize_arrays(arrays, length):
    for array in arrays.values():
        if array.shape[0] != length:
            array.resize((length, *array.shape[1:]))


def _open_real_zarr(path: str | Path):
    root = zarr.open_group(str(Path(path).expanduser()), mode="r")
    if root.attrs.get("format") != CANONICAL_FORMAT or root.attrs.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path} 需要 Real v{SCHEMA_VERSION} Zarr")
    return root


def _check_sources(sources: dict, attrs: dict) -> tuple[set[str], dict[str, int]]:
    """同一录制的所有片段共用留出身份和人工复核范围。"""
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
    """同一条 Raw 可以切成多段。段长、行号和整轮身份决定训练窗口及留出集。"""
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
        if not isinstance(name, str) or name not in sources:
            raise ValueError(f"source_episodes[{i}] has no source_metadata")
        if not isinstance(span, list) or len(span) != 2 or not all(type(x) is int for x in span):
            raise ValueError(f"source_row_ranges[{i}] must be an integer pair")
        start, stop = span
        if not last_stop.get(name, 0) <= start < stop <= limits[name] or stop - start != end - offset:
            raise ValueError(f"source_row_ranges[{i}] disagrees with {name} or episode_ends")
        offset, last_stop[name] = end, stop
    if last_stop.keys() != sources.keys():
        raise ValueError("source_metadata includes an unused Raw source")
    return offset, ids


def holdout_ids(path: str | Path) -> set[str]:
    """按整轮身份排除所有别名和分段，避免同一次示教流入训练集。"""
    root = _open_real_zarr(path)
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
        if processing.get(name) != action_metadata(name):
            raise ValueError(f"{name}: inconsistent action semantics")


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


def check_training_zarr(path: str | Path, *, fields: Collection[str] | None = None) -> None:
    """发布前或复用时核对段边界、数组长度和动作语义，只读取段索引和元数据。"""
    root = _open_real_zarr(path)
    check_training_data(root.get("data"), root.attrs.asdict(), root.get("meta/episode_ends"), fields=fields)


def check_training_data(
    data: zarr.Group | dict[str, zarr.Array],
    attrs: dict,
    episode_ends: np.ndarray | zarr.Array,
    *,
    fields: Collection[str] | None,
    expected_processing: dict | None = None,
) -> None:
    """开环评估直接检查模型实际打开的数组和分段，避免重新打开路径后读到另一份数据。"""
    frames, _ = _check_segments(attrs, episode_ends)
    positive_number("dt", attrs.get("dt"))
    processing = attrs.get("data_processing")
    if not isinstance(data, (zarr.Group, dict)) or not isinstance(processing, dict) or not processing:
        raise ValueError("Real Zarr 缺少 data 或 data_processing")
    if fields is None:
        # 派生标签由使用方检查。声明和实际存在的 Real 字段都应可用。
        declared = attrs.get("fields", [])
        if not isinstance(declared, list) or not all(isinstance(name, str) for name in declared):
            raise ValueError("fields must be a list of field names")
        fields = (set(data.keys()) | set(declared)).intersection(FEATURE_FIELDS)
    selected = TrainingFields(fields)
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
