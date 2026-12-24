from collections import Counter
from typing import NamedTuple

import numpy as np

from dexmani_real.datasets.raw import rgbd
from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.object_tracking.task import transform_task_points
from dexmani_real.observations.alignment import ObservationUnavailable, align_observation

PROCESSING_BYTES, MAX_BATCH_FRAMES = 16 * 1024 * 1024, 128


class AlignedRows(NamedTuple):
    camera: CameraSnapshot | None
    columns: dict[str, np.ndarray]
    image_rows: np.ndarray
    candidates: np.ndarray
    reasons: np.ndarray


def align_episode(reader, spec, runtime, reasons, hoi):
    ticks = reader.ticks
    streams = {name: reader.stream(name) for name in spec.streams}
    # 两端的频率已经各自校验。插值窗口按整纳秒比较，允许等价的浮点表示。
    if "arm" in streams and round(1e9 / reader.arm_feedback_hz) != round(1e9 / runtime.arm.feedback_hz):
        raise RawDataError("arm feedback_hz differs from recording")
    if "camera" in streams and reader.camera_fps != runtime.camera.fps:
        raise RawDataError("camera fps differs from recording")
    anchors = reader.hoi_camera_sequences(hoi) if spec.hoi else None
    first_image = int(streams["camera"]["sequence"][0]) if "camera" in streams else 0
    columns, image_rows = {}, np.full(len(ticks), -1, dtype=np.int64)
    # 纯动作和固定标定字段没有逐拍传感器依赖。
    sensor_rows = np.flatnonzero(reasons == "") if streams else ()
    for i in sensor_rows:
        anchor = int(anchors[i]) if anchors is not None else None
        try:
            row = align_observation(ticks[i], streams, spec, runtime, hoi_sequence=anchor)
        except ObservationUnavailable as exc:
            reasons[i] = str(exc)
            continue
        if row.image_sequence:
            image_rows[i] = row.image_sequence - first_image
        for key, value in row.values.items():
            if key not in columns:
                columns[key] = np.empty((len(ticks), *value.shape), value.dtype)
            columns[key][i] = value
    candidates = np.flatnonzero(reasons == "")
    if not len(candidates):
        raise RawDataError(f"no ticks with complete selected observations {dict(Counter(reasons.tolist()))}")
    camera = None
    if spec.need_rgb or spec.depth:
        if spec.cloud_field:
            camera = reader.calibrated_camera
        else:
            camera = reader.read_camera(include_depth=spec.depth, include_extrinsics=False)
    for name, vector in rgbd.camera_parameters(reader.meta, spec.fields, camera).items():
        columns[name] = np.broadcast_to(vector, (reader.num_ticks, vector.size))
    return AlignedRows(camera, columns, image_rows, candidates, reasons)


def iter_observation_batches(reader, inputs, features, table_plane, *, hoi):
    spec = features.spec
    if inputs.camera is not None:
        features.configure_camera(inputs.camera, table_plane)
    for rows, images in _frame_batches(reader, inputs, features):
        index = slice(rows[0], rows[-1] + 1) if rows[-1] - rows[0] + 1 == len(rows) else rows
        block = {name: source[index] for name, source in inputs.columns.items()}
        block.update(images)
        if hoi is not None:
            block["object_pointcloud"] = transform_task_points(
                hoi.template, hoi.poses[inputs.image_rows[rows]], reader.calibrated_camera.T_xarm_base_from_color
            )
        elif spec.hoi:
            block["object_pointcloud"] = reader.latest("cloud", index, field="object_pointcloud")
            check_finite("object_pointcloud", block["object_pointcloud"], rows)
        yield rows, _observation_fields(block, features, rows)


def _frame_batches(reader, inputs, features):
    ids = inputs.candidates
    if inputs.camera is None:
        for i in range(0, len(ids), MAX_BATCH_FRAMES):
            yield ids[i : i + MAX_BATCH_FRAMES], {}
        return
    images = _camera_rows(reader, features, inputs.image_rows[ids])
    rows: list[int] = []
    batch: list[dict] = []

    def pack():
        return np.asarray(rows), {k: np.stack([frame[k] for frame in batch]) for k in batch[0]}

    for row, image in zip(ids, images, strict=True):
        if image is None:
            inputs.reasons[row] = "pointcloud_invalid"
            continue
        rows.append(row)
        batch.append(image)
        if len(rows) >= MAX_BATCH_FRAMES or len(rows) * sum(a.nbytes for a in image.values()) >= PROCESSING_BYTES:
            yield pack()
            rows.clear()
            batch.clear()
    if rows:
        yield pack()


def check_finite(name, values, rows, *, error=RawDataError):
    valid = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    if not valid.all():
        raise error(f"{name}: nonfinite values at row {rows[valid.argmin()]}")


def _observation_fields(block, features, rows):
    """区分无效实测值和计算出的无效特征。后者须中止本次导出。"""
    spec = features.spec
    for name in spec.fk_inputs:
        check_finite(name, block[name], rows)
    block.update(features.measured(block))
    output = {name: block[name] for name in spec.fields}
    for name, values in output.items():
        # 相机参数在广播前检查，物体点云在读取或变换时检查。
        if values.dtype.kind == "f" and name not in ("camera_intrinsic", "camera_extrinsic", "object_pointcloud"):
            error = RawDataError if name in spec.tactile_fields or name == "joint_state" else ValueError
            check_finite(f"canonical {name}", values, rows, error=error)
        if name in ("point_cloud", "hand_pointcloud", "object_pointcloud"):
            empty = ~values[..., :3].any(axis=(1, 2))
            if empty.any():
                raise ValueError(f"canonical {name}: all XYZ are zero at row {rows[empty.argmax()]}")
    return output


def _camera_rows(reader, features, image_rows):
    """按视频顺序解码，按入选拍的引用顺序返回。回补可跨批复用旧锚点。"""
    last_use = np.full(len(reader.stream("camera")), -1, dtype=np.intp)
    np.maximum.at(last_use, image_rows, np.arange(len(image_rows)))
    needed = last_use >= 0
    if features.spec.need_rgb:
        frames = reader.iter_camera_frames(include_depth=features.projector is not None, needed=needed)
    else:
        depth = reader.depth_frames
        frames = ({"depth": depth[i]} if read else None for i, read in enumerate(needed))

    pending: dict[int, dict | None] = {}
    pos = 0
    for i, frame in enumerate(frames):
        if frame is None:
            continue
        pending[i] = features.image(frame)
        while pos < len(image_rows) and image_rows[pos] <= i:
            src = image_rows[pos]
            yield pending.pop(src) if pos == last_use[src] else pending[src]
            pos += 1
