"""从 Raw 读取所选模态，按批次构造训练特征。这里不写入训练集。"""

from collections import Counter
from typing import NamedTuple

import numpy as np

from dexmani_real.data.raw.schema import RawDataError
from dexmani_real.geometry.camera import CameraSnapshot, camera_features
from dexmani_real.perception.alignment import Unavailable, align
from dexmani_real.perception.features import HAND_FK_FIELDS, RobotFeatures
from dexmani_real.perception.hoi import transform_task_points
from dexmani_real.utils.timing import sampling_clock_ns

PROCESSING_BYTES = 16 * 1024 * 1024
MAX_BATCH_FRAMES = 128


class AlignedRows(NamedTuple):
    """按 Raw 行号索引的对齐结果。候选行固定，转换时只补记空点云的拒绝原因。"""

    camera: CameraSnapshot | None
    columns: dict[str, np.ndarray]
    image_rows: np.ndarray
    candidates: np.ndarray
    reasons: np.ndarray
    warned: dict[str, np.ndarray]


def read_inputs(reader, features: RobotFeatures, runtime, reasons, hoi, *, strict) -> AlignedRows:
    """逐拍冻结与在线相同的可见序号，只展开实际使用的特征。"""
    fields = features.fields
    ticks = reader.ticks
    streams = {name: reader.stream(name) for name in features.streams}
    if "arm" in streams and sampling_clock_ns(reader.parameter("arm", "feedback_hz")) != sampling_clock_ns(
        runtime.arm.feedback_hz
    ):
        raise RawDataError("arm feedback_hz differs from recording")
    if "camera" in streams and reader.parameter("camera_config", "fps") != runtime.camera.fps:
        raise RawDataError("camera fps differs from recording")
    columns = {}
    image_rows = np.full(len(ticks), -1, dtype=np.int64)
    if features.has_actions:
        columns["targets"] = reader.targets
    first = int(streams["camera"]["sequence"][0]) if "camera" in streams else 0
    anchors = reader.hoi_camera_sequences(hoi) if features.hoi else None
    warned = {
        name: np.zeros(len(ticks), bool)
        for name in fields
        if name in ("joint_state", *HAND_FK_FIELDS, *features.tactile_fields)
    }
    for i in np.flatnonzero(reasons == ""):
        tick = ticks[i]
        anchor = int(anchors[i]) if anchors is not None else None
        try:
            warnings: set[str] = set()
            row = align(tick, streams, features, runtime, hoi_sequence=anchor, warnings=warnings)
            for name, mask in warned.items():
                mask[i] = (name if name in features.tactile_fields else "hand_qpos") in warnings
        except Unavailable as exc:
            if strict:
                raise RawDataError(f"tick {i}: {exc}") from exc
            reasons[i] = str(exc)
            continue
        if row.image_sequence:
            image_rows[i] = row.image_sequence - first
        for key, value in row.values.items():
            if key not in columns:
                columns[key] = np.empty((len(ticks), *value.shape), value.dtype)
            columns[key][i] = value
    candidates = np.flatnonzero(reasons == "")
    if not len(candidates):
        raise RawDataError(f"no ticks with complete selected observations {dict(Counter(reasons.tolist()))}")

    intrinsic = reader.camera_matrix if "camera_intrinsic" in fields else None
    transform = reader.camera_extrinsic if "camera_extrinsic" in fields else None
    camera = None
    if features.need_rgb or features.depth:
        if features.cloud_field:
            camera = reader.calibrated_camera
        else:
            camera = reader.read_camera(include_depth=features.depth, include_extrinsics=False)
    for name, vector in camera_features(intrinsic=intrinsic, base_from_color=transform).items():
        columns[name] = np.broadcast_to(vector, (len(ticks), vector.size))
    return AlignedRows(camera, columns, image_rows, candidates, reasons, warned)


def check_finite(name, values, rows, *, error=RawDataError):
    valid = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    if not valid.all():
        raise error(f"{name}: nonfinite values at row {rows[valid.argmin()]}")


def _training_fields(block, features, rows):
    """区分无效实测值和计算出的无效特征。后者须中止本次导出。"""
    for name in features.fk_inputs:
        check_finite(name, block[name], rows)
    block.update(features.measured(block))
    if features.has_actions:
        block.update(features.actions(block.pop("targets")))
    output = {name: block[name] for name in features.fields}
    for name, values in output.items():
        # 相机参数在广播前检查，物体点云在读取或变换时检查。
        if values.dtype.kind == "f" and name not in ("camera_intrinsic", "camera_extrinsic", "object_pointcloud"):
            error = RawDataError if name in features.tactile_fields or name == "joint_state" else ValueError
            check_finite(f"canonical {name}", values, rows, error=error)
        if name in ("point_cloud", "hand_pointcloud", "object_pointcloud"):
            empty = ~values[..., :3].any(axis=(1, 2))
            if empty.any():
                raise ValueError(f"canonical {name}: all XYZ are zero at row {rows[empty.argmax()]}")
    return output


def _camera_rows(reader, features, image_rows, *, strict):
    """按视频顺序解码，按入选拍的引用顺序返回。回补可跨批复用旧锚点。"""
    last_use = np.full(len(reader.stream("camera")), -1, dtype=np.intp)
    np.maximum.at(last_use, image_rows, np.arange(len(image_rows)))
    needed = last_use >= 0
    if features.need_rgb:
        frames = reader.iter_camera_frames(include_depth=features.projector is not None, needed=needed)
    else:
        depth = reader.depth_frames
        frames = ({"depth": depth[i]} if read else None for i, read in enumerate(needed))

    pending: dict[int, dict | None] = {}
    pos = 0
    for i, frame in enumerate(frames):
        if frame is None:
            continue
        image = features.image(frame)
        if image is None and strict:
            raise RawDataError(f"point_cloud unavailable at camera frame {i}")
        pending[i] = image
        while pos < len(image_rows) and image_rows[pos] <= i:
            src = image_rows[pos]
            yield pending.pop(src) if pos == last_use[src] else pending[src]
            pos += 1


def feature_batches(reader, inputs: AlignedRows, features, pointcloud, table_plane, *, hoi, strict=False):
    """按候选行分批，回填空点云的拒绝原因。相机缓冲在下一次迭代前有效。"""
    if inputs.camera is not None:
        features.configure_camera(inputs.camera, pointcloud, table_plane)
    specs: dict[str, np.dtype] = {}
    if features.rgb:
        specs["rgb"] = np.dtype((np.uint8, (*reader.image_shape, 3)))
    if features.depth:
        specs["depth"] = np.dtype((np.uint16, reader.image_shape))
    if features.scene:
        specs["point_cloud"] = np.dtype((np.float32, (pointcloud.num_points, 6)))

    row_bytes = sum(src.nbytes for src in inputs.columns.values()) // reader.num_ticks
    row_bytes += sum(spec.itemsize for spec in specs.values())
    if "hand_pointcloud" in features.fields:
        row_bytes += features.points.nbytes
    if hoi is not None:
        row_bytes += hoi.template["points_local"].nbytes
    elif features.hoi:
        row_bytes += reader.stream("cloud").dtype["object_pointcloud"].itemsize
    candidates = inputs.candidates
    batch_size = max(1, min(len(candidates), MAX_BATCH_FRAMES, PROCESSING_BYTES // row_bytes))
    video = {name: np.empty(batch_size, dtype=spec) for name, spec in specs.items()}
    images = _camera_rows(reader, features, inputs.image_rows[candidates], strict=strict) if video else None
    for start in range(0, len(candidates), batch_size):
        rows = candidates[start : start + batch_size]
        if images is not None:
            count = 0
            for i in rows:
                image = next(images)
                if image is None:
                    inputs.reasons[i] = "pointcloud_invalid"
                    continue
                for name, buffer in video.items():
                    buffer[count] = image[name]
                count += 1
            if not count:
                continue
            if count < len(rows):
                rows = rows[inputs.reasons[rows] == ""]
        index = slice(rows[0], rows[-1] + 1) if rows[-1] - rows[0] + 1 == len(rows) else rows
        block = {name: source[index] for name, source in inputs.columns.items()}
        block.update({name: buffer[: len(rows)] for name, buffer in video.items()})
        if hoi is not None:
            block["object_pointcloud"] = transform_task_points(
                hoi.template, hoi.poses[inputs.image_rows[rows]], reader.camera_extrinsic
            )
        elif features.hoi:
            block["object_pointcloud"] = reader.latest("cloud", index, field="object_pointcloud")
            check_finite("object_pointcloud", block["object_pointcloud"], rows)
        yield rows, _training_fields(block, features, rows)
