import json
import re
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4
import h5py
import numpy as np
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.geometry.camera import CAMERA_SNAPSHOT, CameraSnapshot
from dexmani_real.geometry.pose import is_proper_rotation
from dexmani_real.observations.object_template import validate_task_template
from dexmani_real.utils import reject_if, require
from dexmani_real.utils.io import atomic_file

class HOIAnnotations(NamedTuple):
    template: dict[str, np.ndarray]
    poses: np.ndarray
    complete: np.ndarray
    tracking_config: dict
    annotation_id: str

def require_mesh_digests(names, tracking_config) -> None:
    digests = tracking_config.get("mesh_sha256") if isinstance(tracking_config, dict) else None
    require_raw(
        isinstance(digests, dict)
        and digests.keys() == set(names)
        and all(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) for value in digests.values()),
        "invalid HOI mesh_sha256",
    )

def _pose_arrays(poses, valid, frames: int, objects: int) -> tuple[np.ndarray, np.ndarray]:
    reject_if(poses.shape != (frames, objects, 4, 4) or poses.dtype != np.float32, "invalid HOI pose layout")
    require(valid.shape == (frames, objects) and valid.dtype == bool, "invalid HOI object_valid shape/dtype")
    poses, valid = np.asarray(poses), np.asarray(valid)

    tracked = poses[valid].astype(np.float64)
    is_rigid = np.isfinite(tracked).all(axis=(1, 2))
    if is_rigid.all():
        is_rigid &= (np.abs(tracked[:, 3] - [0, 0, 0, 1]) <= 1e-6).all(axis=1)
        is_rigid &= is_proper_rotation(tracked[:, :3, :3], atol=1e-3)

    if not is_rigid.all():
        frame_idx, obj_idx = np.argwhere(valid)[is_rigid.argmin()]
        raise ValueError(f"invalid HOI pose at row {frame_idx}, object {obj_idx}")
    return poses, valid

def write_hoi(reader, task, poses, object_valid, *, overwrite):
    path = reader.path / "hoi.h5"
    timing = reader.stream("camera")
    template = task.template
    _pose_arrays(poses, object_valid, len(timing), len(template["object_names"]))

    with atomic_file(path, "w+b", overwrite=overwrite) as stream, h5py.File(stream, "w") as data:
        # 重新标注生成新 ID，重复导出时沿用文件中的 ID。
        data.attrs["annotation_id"] = uuid4().hex
        data.attrs["tracking_config"] = json.dumps(task.tracking_config)
        data["camera_timing"] = timing
        data["object_pose_camera"] = poses
        data["object_valid"] = object_valid
        data.attrs["camera_snapshot"] = CAMERA_SNAPSHOT.dump_json(reader.calibrated_camera).decode()

        saved_template = data.create_group("template")
        for key, value in template.items():
            if value.dtype.kind == "U":
                value = value.astype(h5py.string_dtype("utf-8"))
            saved_template[key] = value

def load_hoi(path: Path, raw_timing: np.ndarray, camera: CameraSnapshot) -> HOIAnnotations:
    """只复用与 Raw 相机标定和帧时序一致的位姿。"""
    with h5py.File(path, "r") as data:
        try:
            annotation_id = data.attrs["annotation_id"]
            require(isinstance(annotation_id, str) and annotation_id, "invalid HOI annotation_id")

            saved = CAMERA_SNAPSHOT.validate_json(data.attrs["camera_snapshot"])
            require(
                CAMERA_SNAPSHOT.dump_python(saved) == CAMERA_SNAPSHOT.dump_python(camera),
                "HOI camera differs from Raw",
            )

            saved_timing = data["camera_timing"]
            require(
                saved_timing.dtype == raw_timing.dtype and np.array_equal(saved_timing[()], raw_timing),
                "HOI camera timing differs from Raw",
            )

            group = data["template"]
            template = {
                "object_names": np.asarray(group["object_names"].asstr()[()], dtype=str),
                "offsets": group["offsets"][()],
                "points_local": group["points_local"][()],
            }
            validate_task_template(template)
            tracking_config = json.loads(data.attrs["tracking_config"])
            require_mesh_digests(template["object_names"], tracking_config)

            poses, object_valid = _pose_arrays(
                data["object_pose_camera"],
                data["object_valid"],
                len(raw_timing),
                len(template["object_names"]),
            )
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise RawDataError(f"{path}: {exc}. Recompute with --overwrite") from exc

    # 物体点云按模板拼接，缺任一物体都无法生成该帧的完整点云。
    return HOIAnnotations(
        template, poses,
        complete=object_valid.all(axis=1),
        tracking_config=tracking_config,
        annotation_id=annotation_id,
    )
