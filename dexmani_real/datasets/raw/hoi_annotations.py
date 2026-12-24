"""读写与 Raw 对齐的 HOI 位姿、模板和跟踪来源。"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexmani_real.datasets.raw.rgbd import camera_metadata
from dexmani_real.datasets.raw.schema import CAMERA_TIMING_DTYPE, RawDataError
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.geometry.pose import is_proper_rotation
from dexmani_real.object_tracking.task import validate_task_template
from dexmani_real.utils.io import atomic_file
from dexmani_real.utils.validation import positive_number


@dataclass(frozen=True)
class HOIAnnotations:
    """按 Raw 行读取位姿。所有物体均有效的行才能生成场景点云。"""

    template: dict[str, np.ndarray]
    poses: np.ndarray
    complete: np.ndarray
    source_rows: np.ndarray
    tracking: dict


def _tracking_summary(config: dict) -> dict:
    """提取导出和复用所需的跟踪设置。"""
    if not isinstance(config, dict):
        raise TypeError("HOI tracking_config must be a JSON object")
    settings = config.copy()
    hold = settings.pop("short_hold", None)
    if not isinstance(hold, dict) or "max_age_s" not in hold or not isinstance(hold.get("held_rows"), dict):
        raise ValueError("invalid HOI short_hold")
    repair_gaps = "offline_backtrack" in settings
    if repair_gaps:
        repaired = settings.pop("offline_backtrack")
        if not isinstance(repaired, dict) or not all(isinstance(seqs, list) for seqs in repaired.values()):
            raise ValueError("invalid HOI offline_backtrack")
        settings["repair_window_s"] = positive_number("HOI repair_window_s", settings.get("repair_window_s"))
    return {
        "tracking_config": settings,
        "hold_max_age_s": positive_number("HOI short_hold.max_age_s", hold["max_age_s"]),
        "repair_gaps": repair_gaps,
    }


def _source_rows(config, timing, starts, poses, complete, max_age_s):
    """保持记录存的是相机序号。只允许同段、未过期的直接观测作为锚点。"""
    sequence = timing["sequence"]
    rows = np.arange(len(sequence))
    held = config["short_hold"]["held_rows"]
    if not held:
        return rows
    repaired = {seq for seqs in config.get("offline_backtrack", {}).values() for seq in seqs}
    ttl = int(max_age_s * 1e9)
    for key, seq in held.items():
        row = int(key)
        if str(row) != key or not 0 <= row < len(sequence) or type(seq) is not int:
            raise ValueError(f"invalid HOI hold mapping {key!r} -> {seq!r}")
        anchor = seq - int(sequence[0])  # Raw 读取时已验证相机序号连续。
        start = starts[np.searchsorted(starts, row, side="right") - 1]
        if not (
            start <= anchor < row
            and str(anchor) not in held
            and seq not in repaired
            and complete[anchor]
            and complete[row]
            and 0 <= int(timing["available_ns"][row]) - int(timing["timestamp_ns"][anchor]) < ttl
            and np.array_equal(poses[row], poses[anchor])
        ):
            raise ValueError(f"invalid HOI hold at row {row}, source camera sequence {seq}")
        rows[row] = anchor
    return rows


def _pose_arrays(poses, valid, frames: int, objects: int) -> tuple[np.ndarray, np.ndarray]:
    """在载入 HDF5 数组前核对尺寸。只对标为有效的位姿检查 float32 刚体容差。"""
    if poses.shape != (frames, objects, 4, 4) or poses.dtype != np.float32:
        raise ValueError("invalid HOI object_pose_camera shape/dtype")
    if valid.shape != (frames, objects) or valid.dtype != bool:
        raise ValueError("invalid HOI object_valid shape/dtype")
    poses, valid = np.asarray(poses), np.asarray(valid)
    used = poses[valid].astype(np.float64)
    good = np.isfinite(used).all(axis=(1, 2))
    if good.all():
        good &= (np.abs(used[:, 3] - [0, 0, 0, 1]) <= 1e-6).all(axis=1)
        good &= is_proper_rotation(used[:, :3, :3], atol=1e-3)
    if not good.all():
        row, obj = np.argwhere(valid)[good.argmin()]
        raise ValueError(f"invalid HOI pose at row {row}, object {obj}")
    return poses, valid


def _tracking_timing(rows: np.ndarray, segment_starts: np.ndarray) -> dict[str, np.ndarray]:
    """相机来源、观测时效和连续段共同决定哪些行可以保持或回补。"""
    # 只在 hoi.h5 边界转换字段名与磁盘类型。内部直接使用 Raw 原生相机行。
    timing = np.empty(len(rows), CAMERA_TIMING_DTYPE)
    timing["camera_ns"] = rows["timestamp_ns"]
    timing["camera_sequence"] = rows["sequence"]
    return {
        "camera_timing": timing,
        "observation_ns": rows["available_ns"].astype(np.int64, copy=False),
        "segment_starts": segment_starts,
    }


def write_hoi(
    path,
    template: dict[str, np.ndarray],
    poses: np.ndarray,
    camera: CameraSnapshot,
    *,
    timing: np.ndarray,
    segment_starts: np.ndarray,
    tracking_config: dict,
    object_valid: np.ndarray,
    overwrite=False,
) -> None:
    """记录生成位姿时实际使用的 Raw 标定和时间表。"""
    import h5py

    poses, object_valid = _pose_arrays(
        np.array(poses, dtype=np.float32, copy=True), object_valid, len(timing), len(template["object_names"])
    )
    _tracking_summary(tracking_config)
    poses[~object_valid] = np.nan
    with atomic_file(Path(path), "w+b", overwrite=overwrite) as stream, h5py.File(stream, "w") as data:
        data.attrs["tracking_config"] = json.dumps(tracking_config)
        data["object_pose_camera"] = poses
        data["object_valid"] = object_valid
        data.create_group("camera").attrs.update(camera_metadata(camera))
        for key, values in _tracking_timing(timing, segment_starts).items():
            data[key] = values
        saved_template = data.create_group("template")
        for key, value in template.items():
            if value.dtype.kind == "U":
                value = value.astype(h5py.string_dtype("utf-8"))
            saved_template[key] = value


def load_hoi(path: Path, raw_timing: np.ndarray, segment_starts: np.ndarray, camera: CameraSnapshot) -> HOIAnnotations:
    """标定、时间表或分段发生变化后不能复用旧位姿。"""
    import h5py

    with h5py.File(path, "r") as data:
        try:
            saved_camera = data["camera"].attrs
            for key, value in camera_metadata(camera).items():
                if not np.array_equal(saved_camera[key], value):
                    raise ValueError(f"HOI {key} differs from Raw")
            for key, values in _tracking_timing(raw_timing, segment_starts).items():
                saved = data[key]
                if saved.dtype != values.dtype or not np.array_equal(saved[()], values):
                    raise ValueError(f"HOI {key} differs from Raw")
            group = data["template"]
            template = {
                "object_names": np.asarray(group["object_names"].asstr()[()], dtype=str),
                "offsets": group["offsets"][()],
                "points_local": group["points_local"][()],
            }
            validate_task_template(template)
            poses, valid = _pose_arrays(
                data["object_pose_camera"], data["object_valid"], len(raw_timing), len(template["object_names"])
            )
            config = json.loads(data.attrs["tracking_config"])
            tracking = _tracking_summary(config)
            complete = valid.all(axis=1)
            sources = _source_rows(config, raw_timing, segment_starts, poses, complete, tracking["hold_max_age_s"])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise RawDataError(f"{path}: {exc}. Recompute with --overwrite") from exc
    return HOIAnnotations(template, poses, complete, sources, tracking)
