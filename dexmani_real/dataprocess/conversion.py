"""从 Raw 读取所选模态，按批次构造训练特征。这里不写入训练集。"""

from collections import Counter
from itertools import islice

import numpy as np

from dexmani_real.devices.hand.feedback import TACTILE_SCALE_DIVISOR
from dexmani_real.geometry.camera import camera_features
from dexmani_real.perception.alignment import Unavailable, align
from dexmani_real.perception.features import RGBD_FIELDS, RobotFeatures
from dexmani_real.perception.hoi import transform_task_points
from dexmani_real.storage import schema
from dexmani_real.storage.schema import RawDataError

PROCESSING_BYTES = 16 * 1024 * 1024
MAX_BATCH_FRAMES = 128


def hoi_camera_sequences(ticks, first, annotations, clouds):
    """实时跟踪和离线标注都使用原始锚点。0 表示本拍没有完整场景。"""
    if clouds is not None:
        return clouds["sequence_id"][: len(ticks)]
    if annotations is None:
        return None
    latest = ticks["camera_sequence"] - first
    return np.where(annotations.complete[latest], first + annotations.source_rows[latest], 0)


def read_inputs(reader, features: RobotFeatures, runtime, reasons, hoi, *, strict):
    """逐拍冻结与在线相同的可见序号，只展开实际使用的特征。"""
    fields = features.fields
    ticks = reader.ticks
    streams = {name: reader.stream(name, tactile=features.tactile_fields.values()) for name in features.streams}
    if "arm" in streams and reader.parameters["arm"]["feedback_hz"] != runtime.arm.feedback_hz:
        raise RawDataError("arm feedback_hz differs from recording")
    if "camera" in streams and reader.parameters["camera_config"]["fps"] != runtime.camera.fps:
        raise RawDataError("camera fps differs from recording")
    columns = {}
    image_rows = np.full(len(ticks), -1, dtype=np.int64)
    if features.has_actions:
        columns["targets"] = reader.targets
    clouds = reader.latest("cloud") if "object_pointcloud" in fields and hoi is None else None
    if clouds is not None:
        columns["object_pointcloud"] = clouds["object_pointcloud"]
    if features.tactile_fields and (
        reader.meta.get("hand_tactile_scale_divisor") != TACTILE_SCALE_DIVISOR
        or reader.meta.get("hand_tactile_finger_order") != schema.TACTILE_FINGER_ORDER
    ):
        raise RawDataError("unexpected tactile scale or finger order")
    first = int(streams["camera"]["sequence"][0]) if "camera" in streams else 0
    anchors = hoi_camera_sequences(ticks, first, hoi, clouds)
    for i in np.flatnonzero(reasons == ""):
        tick = ticks[i]
        anchor = int(anchors[i]) if anchors is not None else None
        try:
            row = align(tick, streams, features, runtime, hoi_sequence=anchor)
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
    if not (reasons == "").any():
        raise RawDataError(f"no ticks with complete selected observations {dict(Counter(reasons.tolist()))}")

    intrinsic = reader.camera_matrix if "camera_intrinsic" in fields else None
    transform = reader.camera_extrinsic if "camera_extrinsic" in fields else None
    camera = None
    if not RGBD_FIELDS.isdisjoint(fields):
        if "point_cloud" in fields or "object_pointcloud" in fields:
            camera = reader.calibrated_camera
        else:
            camera = reader.read_camera(include_depth="depth" in fields, include_extrinsics=False)
        with schema.raw_input():
            _ = camera.color.has_distortion
    for name, vector in camera_features(intrinsic=intrinsic, base_from_color=transform).items():
        columns[name] = np.broadcast_to(vector, (len(ticks), vector.size))
    return camera, columns, image_rows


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
        # 相机参数在广播前检查，物体点云在变换时检查。
        if values.dtype.kind == "f" and name not in ("camera_intrinsic", "camera_extrinsic", "object_pointcloud"):
            error = RawDataError if name in features.tactile_fields or name == "joint_state" else ValueError
            check_finite(f"canonical {name}", values, rows, error=error)
        if name in ("point_cloud", "hand_pointcloud", "object_pointcloud"):
            empty = ~values[..., :3].any(axis=(1, 2))
            if empty.any():
                raise ValueError(f"canonical {name}: all XYZ are zero at row {rows[empty.argmax()]}")
    return output


def _camera_rows(reader, keep, features, image_rows, *, strict):
    """按视频顺序只转换一次。回补后可能再次用到旧锚点，最后一次引用时释放。"""
    need_rgb = "rgb" in features.fields or features.processor is not None
    timing = reader.camera_timing
    last_use = np.full(len(timing), -1, dtype=np.intp)
    np.maximum.at(last_use, image_rows[keep], np.flatnonzero(keep))
    needed = last_use >= 0
    if need_rgb:
        frames = reader.iter_camera_frames(include_depth=features.projector is not None, needed=needed)
    else:
        depth = reader.data_file["streams/depth"]
        frames = ({"depth": depth[i]} if read else None for i, read in enumerate(needed))

    pending: dict[int, dict | None] = {}
    tick = 0
    for i, frame in enumerate(frames):
        if frame is not None:
            image = features.image(frame)
            if image is None and strict:
                raise RawDataError(f"point_cloud unavailable at camera frame {i}")
            pending[i] = image
        while tick < len(keep) and (not keep[tick] or image_rows[tick] <= i):
            src = image_rows[tick]
            if not keep[tick]:
                yield None
            else:
                yield pending.pop(src) if tick == last_use[src] else pending[src]
            tick += 1


def feature_batches(reader, sources, camera, features, pointcloud, table_plane, *, keep, hoi, image_rows, strict=False):
    """逐块返回实际写入的 Raw 行号与特征。相机缓冲在下一次迭代前有效。"""
    fields = features.fields
    if camera is not None:
        features.configure_camera(camera, pointcloud, table_plane)
    specs: dict[str, np.dtype] = {}
    if "rgb" in fields:
        specs["rgb"] = np.dtype((np.uint8, (*reader.image_shape, 3)))
    if "depth" in fields:
        specs["depth"] = np.dtype((np.uint16, reader.image_shape))
    if "point_cloud" in fields:
        specs["point_cloud"] = np.dtype((np.float32, (pointcloud.num_points, 6)))

    row_bytes = sum(src.nbytes for src in sources.values()) // reader.num_ticks
    row_bytes += sum(spec.itemsize for spec in specs.values())
    if "hand_pointcloud" in fields:
        row_bytes += features.points.nbytes
    if hoi is not None:
        row_bytes += hoi.template["points_local"].nbytes
    batch_size = min(reader.num_ticks, MAX_BATCH_FRAMES, max(1, PROCESSING_BYTES // row_bytes))
    starts = range(0, reader.num_ticks, batch_size)
    # 视频仍按 Raw 行顺序解码，输出缓冲只需容纳一批中最多的入选行。
    video = {name: np.empty(batch_size, dtype=spec) for name, spec in specs.items()}
    images = _camera_rows(reader, keep, features, image_rows, strict=strict)
    for start in starts:
        end = min(reader.num_ticks, start + batch_size)
        selected = keep[start:end]
        if video:
            selected = np.zeros(end - start, dtype=bool)
            count = 0
            for i, image in enumerate(islice(images, end - start)):
                if image:
                    selected[i] = True
                    for name, buffer in video.items():
                        buffer[count] = image[name]
                    count += 1
        rows = start + np.flatnonzero(selected)
        if not len(rows):
            continue
        block = {name: source[start:end] for name, source in sources.items()}
        if not selected.all():
            block = {name: values[selected] for name, values in block.items()}
        block.update({name: buffer[: len(rows)] for name, buffer in video.items()})
        if hoi is not None:
            block["object_pointcloud"] = transform_task_points(
                hoi.template, hoi.poses[image_rows[rows]], reader.camera_extrinsic
            )
        yield rows, _training_fields(block, features, rows)
