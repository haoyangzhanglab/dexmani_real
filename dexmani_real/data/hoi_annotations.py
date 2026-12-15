"""读写与 Raw 对齐的 HOI 位姿、模板和跟踪来源。"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexmani_real.config import positive_seconds
from dexmani_real.data.schema import (
    CAMERA_TIMING_DTYPE,
    CAMERA_TIMING_FIELDS,
    TIMING_ROW_DTYPE,
    RawDataError,
    validate_segment_starts,
)
from dexmani_real.perception.hoi import validate_task_template
from dexmani_real.utils.io import atomic_file


@dataclass(frozen=True)
class HOIAnnotations:
    """位姿和有效性按 Raw 行排列。读完即可关闭文件。"""

    template: dict[str, np.ndarray]
    poses: np.ndarray
    valid: np.ndarray
    tracking: dict


def _tracking_summary(config: dict) -> dict:
    """将逐行保持和回补记录汇总为导出和复用所需的设置与计数。"""
    if not isinstance(config, dict):
        raise TypeError("HOI tracking_config must be a JSON object")
    settings = config.copy()
    hold = settings.pop("short_hold", None)
    repaired = settings.pop("offline_backtrack", {})
    if not isinstance(hold, dict) or "max_age_s" not in hold or not isinstance(hold.get("held_rows"), dict):
        raise ValueError("invalid HOI short_hold")
    if not isinstance(repaired, dict) or not all(isinstance(seqs, list) for seqs in repaired.values()):
        raise ValueError("invalid HOI offline_backtrack")
    return {
        "tracking_config": settings,
        "hold_max_age_s": positive_seconds("HOI short_hold.max_age_s", hold["max_age_s"]),
        "held_rows": len(hold["held_rows"]),
        "repair_gaps": "offline_backtrack" in config,
        "backfilled_object_poses": sum(map(len, repaired.values())),
    }


def template_metadata(template) -> dict:
    """有序名称、分段、局部点坐标共同决定模型看到的点序。"""
    names = template["object_names"].tolist()
    digest = hashlib.sha256(json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode())
    digest.update(np.asarray(template["offsets"], dtype="<i8").tobytes())
    digest.update(np.asarray(template["points_local"], dtype="<f4").tobytes())
    return {"object_names": names, "template_sha256": digest.hexdigest()}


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
        rotation = used[:, :3, :3]
        good &= (np.abs(used[:, 3] - [0, 0, 0, 1]) <= 1e-6).all(axis=1)
        good &= (np.abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3)) <= 1e-3).all(axis=(1, 2))
        good &= np.abs(np.linalg.det(rotation) - 1) <= 1e-3
    if not good.all():
        row, obj = np.argwhere(valid)[good.argmin()]
        raise ValueError(f"invalid HOI pose at row {row}, object {obj}")
    return poses, valid


def _tracking_timing(rows: np.ndarray, segment_starts: np.ndarray) -> dict[str, np.ndarray]:
    """相机来源、观测时效和连续段共同决定哪些行可以保持或回补。"""
    return {
        "camera_timing": rows[list(CAMERA_TIMING_FIELDS)].astype(CAMERA_TIMING_DTYPE),
        "observation_ns": rows["observation_ns"],
        "segment_starts": segment_starts,
    }


def write_hoi(
    path,
    template: dict[str, np.ndarray],
    poses: np.ndarray,
    base_from_camera: np.ndarray,
    *,
    timing: np.ndarray,
    segment_starts: np.ndarray,
    tracking_config: dict,
    object_valid: np.ndarray,
    overwrite=False,
) -> None:
    """模板和外参由 load_task_template 和 RawReader 校验，这里核对新生成的标注并原子发布。"""
    import h5py

    frames = len(timing)
    if timing.shape != (frames,) or timing.dtype != TIMING_ROW_DTYPE or not frames:
        raise ValueError("invalid HOI Raw timing")
    validate_segment_starts(segment_starts, frames, path)
    poses, object_valid = _pose_arrays(
        np.array(poses, dtype=np.float32, copy=True), object_valid, frames, len(template["object_names"])
    )
    _tracking_summary(tracking_config)
    poses[~object_valid] = np.nan
    with atomic_file(Path(path), "w+b", overwrite=overwrite) as stream, h5py.File(stream, "w") as data:
        data.attrs["tracking_config"] = json.dumps(tracking_config)
        data["object_pose_camera"] = poses
        data["object_valid"] = object_valid
        data["base_from_camera"] = base_from_camera
        for key, values in _tracking_timing(timing, segment_starts).items():
            data[key] = values
        saved_template = data.create_group("template")
        for key, value in template.items():
            if value.dtype.kind == "U":
                value = value.astype(h5py.string_dtype("utf-8"))
            saved_template[key] = value


def load_hoi(
    path: Path, raw_timing: np.ndarray, segment_starts: np.ndarray, base_from_camera: np.ndarray
) -> HOIAnnotations:
    """核对时间、分段、外参和模板。物体点云只从模板和有效位姿生成。"""
    import h5py

    with h5py.File(path, "r") as data:
        try:
            if "object_pointcloud" in data:
                raise ValueError("unsupported HOI object_pointcloud cache")
            if not np.array_equal(data["base_from_camera"][()], base_from_camera):
                raise ValueError("HOI base_from_camera conflicts with Raw")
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
            tracking = _tracking_summary(json.loads(data.attrs["tracking_config"]))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise RawDataError(f"{path}: {exc}. Recompute with --overwrite") from exc
    return HOIAnnotations(template, poses, valid, tracking)
