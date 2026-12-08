"""读写与 Raw 对齐的 HOI 标注和物体点云。"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.config.perception import HOI_NUM_POINTS
from dexmani_real.data.raw import (
    CAMERA_TIMING_DTYPE,
    CAMERA_TIMING_FIELDS,
    RawDataError,
    decode_camera_extrinsic,
)
from dexmani_real.geometry.pose import ROTATION_ATOL, validate_rigid_transform
from dexmani_real.perception.hoi import transform_task_points, validate_task_template
from dexmani_real.utils.io import publish

if TYPE_CHECKING:
    from dexmani_real.data.raw_reader import RawReader



def write_hoi(
    path,
    template,
    poses,
    base_from_camera,
    *,
    camera_timing,
    quality,
    tracking_config,
    object_valid,
    overwrite=False,
) -> Path:
    """原子发布 HOI 标注并返回实际写入的路径。"""
    import h5py

    template = {key: np.asarray(value) for key, value in template.items()}
    validate_task_template(template)
    base_from_camera = validate_rigid_transform(base_from_camera, label="HOI base_from_camera")
    poses = np.array(poses, dtype=np.float32, copy=True)
    frames = len(poses)
    if camera_timing.shape != (frames,) or camera_timing.dtype != CAMERA_TIMING_DTYPE:
        raise ValueError("HOI camera_timing must match the pose rows")
    objects = len(template["object_names"])
    expected = (frames, objects)
    if poses.shape != (*expected, 4, 4):
        raise ValueError("HOI pose shape mismatch")
    object_valid = np.asarray(object_valid)
    if object_valid.shape != expected or object_valid.dtype != bool:
        raise ValueError("HOI validity shape/dtype mismatch")
    if not np.isfinite(poses[object_valid]).all():
        raise ValueError("Nonfinite valid HOI pose")
    poses[~object_valid] = np.nan
    valid = object_valid.all(axis=1)
    if frames == 0 or len(quality) != frames or any(len(row) != objects for row in quality):
        raise ValueError("HOI quality shape does not match poses/template")
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    try:
        os.close(fd)
        with h5py.File(temporary, "w") as data:
            data.attrs["tracking_config"] = json.dumps(tracking_config)
            data.create_dataset("object_pose_camera", data=poses)
            data.create_dataset("object_valid", data=object_valid)
            data.create_dataset("base_from_camera", data=base_from_camera)
            data.create_dataset("camera_timing", data=camera_timing)
            saved_template = data.create_group("template")
            for key, value in template.items():
                if value.dtype.kind == "U":
                    value = value.astype(h5py.string_dtype("utf-8"))
                saved_template.create_dataset(key, data=value)
            quality_group = data.create_group("quality")
            for key in sorted({key for row in quality for obj in row for key in obj}):
                values = np.array(
                    [[obj.get(key, np.nan) for obj in row] for row in quality], dtype=float
                )
                quality_group.create_dataset(key, data=values)
            cloud = data.create_dataset(
                "object_pointcloud", (frames, HOI_NUM_POINTS, 3), dtype="f4",
                chunks=(1, HOI_NUM_POINTS, 3),
            )
            for start in range(0, frames, 128):
                selected = valid[start : start + 128]
                points = np.zeros((len(selected), HOI_NUM_POINTS, 3), np.float32)
                if selected.any():
                    points[selected] = transform_task_points(
                        template, poses[start : start + 128][selected], base_from_camera
                    )
                cloud[start : start + 128] = points
        if overwrite:
            os.replace(temporary, path)
        else:
            publish(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


@contextmanager
def open_hoi_file(reader: RawReader, *, expected_template: dict[str, np.ndarray] | None = None):
    """打开已与 Raw 对齐的标注，可同时核对任务模板。在上下文退出时关闭文件。"""
    import h5py

    path = reader.path / "hoi.h5"
    raw_timing = reader["timing/rows"]
    with h5py.File(path, "r") as annotations:
        transform = annotations.get("base_from_camera")
        if not isinstance(transform, h5py.Dataset) or transform.shape != (4, 4):
            raise RawDataError("HOI base_from_camera must be a (4, 4) dataset")
        recorded = decode_camera_extrinsic(reader.meta)
        annotated = validate_rigid_transform(transform[()], label="HOI base_from_camera")
        if not np.allclose(recorded, annotated, atol=ROTATION_ATOL, rtol=0):
            raise RawDataError("HOI base_from_camera conflicts with Raw camera_T_xarm_base_from_color")
        template: dict[str, np.ndarray] = {}
        for key in ("object_names", "offsets", "points_local"):
            dataset = annotations.get(f"template/{key}")
            if not isinstance(dataset, h5py.Dataset):
                raise RawDataError(f"{path}: missing HOI template/{key}")
            if key == "object_names":
                if h5py.check_string_dtype(dataset.dtype) is None:
                    raise RawDataError(f"{path}: HOI template/object_names must contain strings")
                template[key] = np.asarray(dataset.asstr()[()], dtype=str)
            else:
                template[key] = np.asarray(dataset[()])
        try:
            validate_task_template(template)
        except ValueError as exc:
            raise RawDataError(f"{path}: {exc}") from exc
        if expected_template is not None:
            for key, saved in template.items():
                if not np.array_equal(saved, expected_template[key]):
                    raise RawDataError(f"{path}: template/{key} 与指定任务不一致，请核对 --task-dir")
        frames, objects = len(raw_timing), len(template["object_names"])
        for name, shape, dtype in (
            ("object_pose_camera", (frames, objects, 4, 4), np.float32),
            ("object_valid", (frames, objects), bool),
            ("object_pointcloud", (frames, HOI_NUM_POINTS, 3), np.float32),
        ):
            dataset = annotations.get(name)
            if not isinstance(dataset, h5py.Dataset) or dataset.shape != shape or dataset.dtype != dtype:
                raise RawDataError(f"{path}: invalid HOI {name} shape/dtype")
        quality = annotations.get("quality")
        if not isinstance(quality, h5py.Group):
            raise RawDataError(f"{path}: missing or invalid HOI quality group")
        for name, dataset in quality.items():
            if not isinstance(dataset, h5py.Dataset) or dataset.shape != (frames, objects):
                raise RawDataError(f"{path}: invalid HOI quality/{name} shape")
        timing = annotations.get("camera_timing")
        if not isinstance(timing, h5py.Dataset) or timing.shape != raw_timing.shape or timing.dtype != CAMERA_TIMING_DTYPE:
            raise RawDataError(f"{path}: missing or invalid HOI camera_timing; re-annotate with --overwrite")
        if not np.array_equal(timing[:], raw_timing.fields(CAMERA_TIMING_FIELDS)[:]):
            raise RawDataError(f"{path}: HOI camera_timing differs from Raw; re-annotate with --overwrite")
        yield annotations
