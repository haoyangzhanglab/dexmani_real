import json
from pathlib import Path
from typing import NamedTuple
import h5py
import numpy as np
from dexmani_real.datasets.raw.rgbd import camera_metadata
from dexmani_real.datasets.raw.schema import CAMERA_TIMING_DTYPE, RawDataError
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.geometry.pose import is_proper_rotation
from dexmani_real.object_tracking.task import validate_task_template
from dexmani_real.utils import positive_number, reject_if, require
from dexmani_real.utils.io import atomic_file

class HOIAnnotations(NamedTuple):
    template: dict[str, np.ndarray]
    poses: np.ndarray
    complete: np.ndarray
    source_rows: np.ndarray
    tracking: dict

def _read_tracking(raw, timing, starts, poses, complete):
    """还原跟踪设置和每行实际引用的相机帧。保持只允许引用同段内未过期的直接观测。"""
    config = json.loads(raw)
    require(isinstance(config, dict), "HOI tracking_config must be a JSON object", TypeError)
    hold = config.pop("short_hold")
    if not isinstance(hold, dict) or not isinstance(hold.get("held_rows"), dict):
        raise TypeError("invalid HOI short_hold")
    age = positive_number("HOI short_hold.max_age_s", hold["max_age_s"])
    repair_gaps = "offline_backtrack" in config
    repaired = config.pop("offline_backtrack", {})
    if repair_gaps:
        if not isinstance(repaired, dict) or not all(isinstance(seqs, list) for seqs in repaired.values()):
            raise ValueError("invalid HOI offline_backtrack")
        config["repair_window_s"] = positive_number("HOI repair_window_s", config["repair_window_s"])
    settings = {"tracking_config": config, "hold_max_age_s": age, "repair_gaps": repair_gaps}
    sequence, held = timing["sequence"], hold["held_rows"]
    rows = np.arange(len(sequence))
    if not held:
        return settings, rows
    repaired = {seq for seqs in repaired.values() for seq in seqs}
    ttl = int(age * 1e9)
    for key, seq in held.items():
        row = int(key)
        reject_if(str(row) != key or not 0 <= row < len(sequence) or type(seq) is not int, "invalid HOI hold mapping")
        anchor = seq - int(sequence[0])  # Raw 读取时已验证相机序号连续。
        start = starts[np.searchsorted(starts, row, side="right") - 1]
        message = f"invalid HOI hold at row {row}, source camera sequence {seq}"
        require(start <= anchor < row and str(anchor) not in held and seq not in repaired, message)
        age_ns = int(timing["available_ns"][row]) - int(timing["timestamp_ns"][anchor])
        require(0 <= age_ns < ttl and complete[anchor] and complete[row], message)
        require(np.array_equal(poses[row], poses[anchor]), message)
        rows[row] = anchor
    return settings, rows

def _pose_arrays(poses, valid, frames: int, objects: int) -> tuple[np.ndarray, np.ndarray]:
    reject_if(poses.shape != (frames, objects, 4, 4) or poses.dtype != np.float32, "invalid HOI pose layout")
    require(valid.shape == (frames, objects) and valid.dtype == bool, "invalid HOI object_valid shape/dtype")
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
    # 只在 hoi.h5 边界转换字段名与磁盘类型。内部直接使用 Raw 原生相机行。
    timing = np.rec.fromarrays([rows["timestamp_ns"], rows["sequence"]], dtype=CAMERA_TIMING_DTYPE)
    stamp = rows["available_ns"].astype(np.int64, copy=False)
    return {"camera_timing": timing, "observation_ns": stamp, "segment_starts": segment_starts}

def write_hoi(reader, task, result, *, overwrite):
    path, timing = reader.path / "hoi.h5", reader.stream("camera")
    poses, object_valid, provenance = result
    template = task.template
    tracking_config = task.settings["tracking_config"] | provenance
    _pose_arrays(poses, object_valid, len(timing), len(template["object_names"]))
    poses[~object_valid] = np.nan
    with atomic_file(path, "w+b", overwrite=overwrite) as stream, h5py.File(stream, "w") as data:
        data.attrs["tracking_config"] = json.dumps(tracking_config)
        data["object_pose_camera"], data["object_valid"] = poses, object_valid
        data.create_group("camera").attrs.update(camera_metadata(reader.calibrated_camera))
        for key, values in _tracking_timing(timing, reader.camera_segment_starts).items():
            data[key] = values
        saved_template = data.create_group("template")
        for key, value in template.items():
            if value.dtype.kind == "U":
                value = value.astype(h5py.string_dtype("utf-8"))
            saved_template[key] = value

def load_hoi(path: Path, raw_timing: np.ndarray, segment_starts: np.ndarray, camera: CameraSnapshot) -> HOIAnnotations:
    """标定、时间表或分段发生变化后不能复用旧位姿。"""
    with h5py.File(path, "r") as data:
        try:
            saved_camera = data["camera"].attrs
            for key, value in camera_metadata(camera).items():
                require(np.array_equal(saved_camera[key], value), f"HOI {key} differs from Raw")
            for key, values in _tracking_timing(raw_timing, segment_starts).items():
                saved = data[key]
                if saved.dtype != values.dtype or not np.array_equal(saved[()], values):
                    raise ValueError(f"HOI {key} differs from Raw")
            group = data["template"]
            template = {
                "object_names": np.asarray(group["object_names"].asstr()[()], dtype=str), "offsets": group["offsets"][()],
                "points_local": group["points_local"][()]
            }
            validate_task_template(template)
            poses, valid = _pose_arrays(data["object_pose_camera"], data["object_valid"], len(raw_timing),
                                        len(template["object_names"]))
            complete = valid.all(axis=1)
            tracking, sources = _read_tracking(data.attrs["tracking_config"], raw_timing, segment_starts, poses, complete)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise RawDataError(f"{path}: {exc}. Recompute with --overwrite") from exc
    return HOIAnnotations(template, poses, complete, sources, tracking)
