from collections import Counter
from typing import NamedTuple
import numpy as np
from more_itertools import constrained_batches, sliced
from dexmani_real.actions import encode_actions
from dexmani_real.datasets.raw import rgbd
from dexmani_real.datasets.raw.hoi_annotations import HOIAnnotations
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.object_tracking.task import transform_task_points
from dexmani_real.observations.alignment import ObservationUnavailable, align_observation
from dexmani_real.observations.features import ObservationFeatures

PROCESSING_BYTES, MAX_BATCH_FRAMES = 16 * 1024 * 1024, 128

class AlignedRows(NamedTuple):
    reader: RawEpisodeReader
    features: ObservationFeatures
    hoi: HOIAnnotations | None
    camera: CameraSnapshot | None
    columns: dict[str, np.ndarray]
    image_rows: np.ndarray
    reasons: np.ndarray

def align_episode(reader, features, reasons, hoi):
    spec, runtime = features.spec, features.runtime
    ticks, streams = reader.ticks, {name: reader.stream(name) for name in spec.streams}
    if "arm" in streams and reader.arm_period_ns != round(1e9 / runtime.arm.feedback_hz):
        raise RawDataError("arm feedback_hz differs from recording")
    if "camera" in streams and reader.camera_fps != runtime.camera.fps:
        raise RawDataError("camera fps differs from recording")
    anchors = reader.hoi_camera_sequences(hoi) if spec.hoi else None
    first_image = int(streams["camera"]["sequence"][0]) if "camera" in streams else 0
    columns, image_rows = {}, np.full(len(ticks), -1, dtype=np.int64)
    sensor_rows = np.flatnonzero(reasons == "") if streams else ()  # 纯动作和固定标定字段没有逐拍传感器依赖。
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
    if not np.any(reasons == ""):
        raise RawDataError(f"no ticks with complete selected observations {dict(Counter(reasons.tolist()))}")
    camera = None
    if spec.needs_images:
        camera = (reader.calibrated_camera
                  if spec.cloud_field else reader.read_camera(include_depth=spec.depth, include_extrinsics=False))
    for name, vector in rgbd.camera_parameters(reader.meta, spec.fields, camera).items():
        columns[name] = np.broadcast_to(vector, (reader.num_ticks, vector.size))
    return AlignedRows(reader, features, hoi, camera, columns, image_rows, reasons)

def frame_batches(inputs: AlignedRows):
    ids = np.flatnonzero(inputs.reasons == "")
    if not inputs.camera:
        for rows in sliced(ids, MAX_BATCH_FRAMES):
            yield rows, {}
        return
    frames = _camera_rows(inputs.reader, inputs.features, inputs.image_rows[ids])

    def usable():
        for row, image in zip(ids, frames, strict=True):
            if image is None:
                inputs.reasons[row] = "pointcloud_invalid"
            else:
                yield row, image

    def nbytes(record):
        return sum(a.nbytes for a in record[1].values())

    for batch in constrained_batches(usable(), PROCESSING_BYTES, MAX_BATCH_FRAMES, nbytes, strict=False):
        indices, images = zip(*batch, strict=True)
        yield np.asarray(indices), {k: np.stack([frame[k] for frame in images]) for k in images[0]}

def check_finite(name, values, rows, *, error=RawDataError):
    valid = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    if not valid.all():
        raise error(f"{name}: nonfinite values at row {rows[valid.argmin()]}")

def feature_batch(inputs: AlignedRows, rows, block, *, actions, arm_fk):
    """按相同的行号取全部模态，原始行错误和特征计算错误分开处理。"""
    features, reader, hoi = inputs.features, inputs.reader, inputs.hoi
    spec = features.spec
    block.update({name: col[rows] for name, col in inputs.columns.items()})
    if hoi is not None:
        block["object_pointcloud"] = transform_task_points(hoi.template, hoi.poses[inputs.image_rows[rows]],
                                                           reader.calibrated_camera.T_xarm_base_from_color)
    elif spec.hoi:
        block["object_pointcloud"] = reader.latest("cloud", rows)["object_pointcloud"]
        check_finite("object_pointcloud", block["object_pointcloud"], rows)
    for name in spec.fk_inputs:
        check_finite(name, block[name], rows)
    block.update(features.measured(block))
    output = {name: block[name] for name in spec.fields}
    if actions:
        output.update(encode_actions(reader.targets[rows], actions, arm_fk=arm_fk))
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

def _camera_rows(reader, features, image_rows):  # 按视频顺序解码，按入选拍的引用顺序返回。回补可跨批复用旧锚点。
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
