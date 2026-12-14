"""读写与 Raw 对齐的 HOI 标注和物体点云。"""

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from dexmani_real.config.perception import HOI_NUM_POINTS
from dexmani_real.data.schema import CAMERA_TIMING_DTYPE, RawDataError
from dexmani_real.perception.hoi import transform_task_points, validate_task_template
from dexmani_real.utils.io import atomic_file


def write_hoi(
    path,
    template: dict[str, np.ndarray],
    poses: np.ndarray,
    base_from_camera: np.ndarray,
    *,
    camera_timing,
    quality,
    tracking_config,
    object_valid: np.ndarray,
    overwrite=False,
) -> None:
    """模板和外参由 load_task_template 和 RawReader 校验，这里核对新生成的标注并原子发布。"""
    import h5py

    poses = np.array(poses, dtype=np.float32, copy=True)
    frames = len(poses)
    if camera_timing.shape != (frames,) or camera_timing.dtype != CAMERA_TIMING_DTYPE:
        raise ValueError("HOI camera_timing must match the pose rows")
    objects = len(template["object_names"])
    expected = (frames, objects)
    if poses.shape != (*expected, 4, 4):
        raise ValueError("HOI pose shape mismatch")
    if object_valid.shape != expected or object_valid.dtype != bool:
        raise ValueError("HOI validity shape/dtype mismatch")
    if not np.isfinite(poses[object_valid]).all():
        raise ValueError("Nonfinite valid HOI pose")
    poses[~object_valid] = np.nan
    valid = object_valid.all(axis=1)
    if frames == 0 or len(quality) != frames or any(len(row) != objects for row in quality):
        raise ValueError("HOI quality shape does not match poses/template")
    with atomic_file(Path(path), "w+b", overwrite=overwrite) as stream, h5py.File(stream, "w") as data:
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
            values = np.array([[obj.get(key, np.nan) for obj in row] for row in quality], dtype=float)
            quality_group.create_dataset(key, data=values)
        cloud = data.create_dataset(
            "object_pointcloud", (frames, HOI_NUM_POINTS, 3), dtype="f4", chunks=(1, HOI_NUM_POINTS, 3)
        )
        for start in range(0, frames, 128):
            selected = valid[start : start + 128]
            points = np.zeros((len(selected), HOI_NUM_POINTS, 3), np.float32)
            if selected.any():
                points[selected] = transform_task_points(
                    template, poses[start : start + 128][selected], base_from_camera
                )
            cloud[start : start + 128] = points


@contextmanager
def open_hoi_file(path: Path, raw_timing, base_from_camera):
    """打开并校验与 Raw 对齐的标注，返回文件和已解码的模板。"""
    import h5py

    with h5py.File(path, "r") as annotations:
        # 标注直接保存 Raw 中已核对的外参和来源时间，不重新估计或舍入。
        try:
            if not np.array_equal(annotations["base_from_camera"][()], base_from_camera):
                raise ValueError("HOI base_from_camera conflicts with Raw")
            timing = annotations["camera_timing"]
            if timing.dtype != CAMERA_TIMING_DTYPE or not np.array_equal(timing[:], raw_timing):
                raise ValueError("HOI camera_timing differs from Raw")
            saved = annotations["template"]
            template = {
                "object_names": np.asarray(saved["object_names"].asstr()[()], dtype=str),
                "offsets": saved["offsets"][()],
                "points_local": saved["points_local"][()],
            }
            validate_task_template(template)
            frames, objects = len(raw_timing), len(template["object_names"])
            for name, shape, dtype in (
                ("object_pose_camera", (frames, objects, 4, 4), np.float32),
                ("object_valid", (frames, objects), bool),
                ("object_pointcloud", (frames, HOI_NUM_POINTS, 3), np.float32),
            ):
                dataset = annotations[name]
                if dataset.shape != shape or dataset.dtype != dtype:
                    raise ValueError(f"invalid HOI {name} shape/dtype")
            for name, dataset in annotations["quality"].items():
                if dataset.shape != (frames, objects):
                    raise ValueError(f"invalid HOI quality/{name} shape")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise RawDataError(f"{path}: {exc}") from exc
        yield annotations, template
