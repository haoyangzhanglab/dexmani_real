"""从 Raw 读取所选模态，按批次构造训练特征。这里不写入训练集。"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from dexmani_real.configs.perception.pointcloud import HOI_POINT_SHAPE
from dexmani_real.datasets.raw import rgbd
from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.object_tracking.task import transform_task_points
from dexmani_real.observations.alignment import ObservationUnavailable, align_observation
from dexmani_real.observations.spec import HAND_FK_FIELDS, ObservationSpec

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig
    from dexmani_real.datasets.raw.hoi_annotations import HOIAnnotations
    from dexmani_real.datasets.raw.reader import RawEpisodeReader
    from dexmani_real.observations.features import ObservationFeatures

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


def align_episode(
    reader: RawEpisodeReader,
    spec: ObservationSpec,
    runtime: RealConfig,
    reasons: np.ndarray,
    hoi: HOIAnnotations | None,
    *,
    strict: bool,
) -> AlignedRows:
    """逐拍冻结与在线相同的可见序号，只展开实际使用的特征。"""
    ticks = reader.ticks
    streams = {name: reader.stream(name) for name in spec.streams}
    # 两端的频率已经各自校验。插值窗口按整纳秒比较，允许等价的浮点表示。
    if "arm" in streams and round(1e9 / reader.arm_feedback_hz) != round(1e9 / runtime.arm.feedback_hz):
        raise RawDataError("arm feedback_hz differs from recording")
    if "camera" in streams and reader.camera_fps != runtime.camera.fps:
        raise RawDataError("camera fps differs from recording")
    anchors = reader.hoi_camera_sequences(hoi) if spec.hoi else None
    first_image = int(streams["camera"]["sequence"][0]) if "camera" in streams else 0
    columns = {}
    image_rows = np.full(len(ticks), -1, dtype=np.int64)
    warning_rows = {name: np.zeros(len(ticks), bool) for name in spec.tactile_fields}
    if "hand_qpos" in spec.joint_inputs:
        warning_rows["hand_qpos"] = np.zeros(len(ticks), bool)

    # 纯动作和固定标定字段没有逐拍传感器依赖。
    sensor_rows = np.flatnonzero(reasons == "") if streams else ()
    for i in sensor_rows:
        anchor = int(anchors[i]) if anchors is not None else None
        warnings: set[str] = set()
        try:
            row = align_observation(ticks[i], streams, spec, runtime, hoi_sequence=anchor, warnings=warnings)
        except ObservationUnavailable as exc:
            if strict:
                raise RawDataError(f"tick {i}: {exc}") from exc
            reasons[i] = str(exc)
            continue
        for name in warnings:
            warning_rows[name][i] = True
        if row.image_sequence:
            image_rows[i] = row.image_sequence - first_image
        for key, value in row.values.items():
            if key not in columns:
                columns[key] = np.empty((len(ticks), *value.shape), value.dtype)
            columns[key][i] = value
    candidates = np.flatnonzero(reasons == "")
    if not len(candidates):
        raise RawDataError(f"no ticks with complete selected observations {dict(Counter(reasons.tolist()))}")

    # 关节和手部几何共享插值端点的告警。触觉沿用各指最近一次有效采样的告警。
    if "hand_qpos" in warning_rows:
        joint_warnings = warning_rows.pop("hand_qpos")
        for name in spec.fields:
            if name in ("joint_state", *HAND_FK_FIELDS):
                warning_rows[name] = joint_warnings
    camera = None
    if spec.need_rgb or spec.depth:
        if spec.cloud_field:
            camera = reader.calibrated_camera
        else:
            camera = reader.read_camera(include_depth=spec.depth, include_extrinsics=False)
    for name, vector in rgbd.camera_parameters(reader.meta, spec.fields, camera).items():
        columns[name] = np.broadcast_to(vector, (reader.num_ticks, vector.size))
    return AlignedRows(camera, columns, image_rows, candidates, reasons, warning_rows)


def iter_observation_batches(
    reader, inputs: AlignedRows, features: ObservationFeatures, table_plane, *, hoi, strict=False
):
    """按候选行分批，回填空点云的拒绝原因。相机缓冲在下一次迭代前有效。"""
    spec = features.spec
    if inputs.camera is not None:
        features.configure_camera(inputs.camera, table_plane)
    for rows, images in _frame_batches(reader, inputs, features, strict=strict):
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


def _batch_size(inputs: AlignedRows, features: ObservationFeatures, image: dict[str, np.ndarray]) -> int:
    """按实际图像、观测列和模板的大小估算，不为本次未选择的字段预留缓冲。"""
    row_bytes = sum(column.nbytes // len(column) for column in inputs.columns.values())
    row_bytes += sum(values.nbytes for values in image.values())
    if "hand_pointcloud" in features.spec.fields:
        row_bytes += features.points.nbytes
    if features.spec.hoi:
        # 实时跟踪和离线位姿变换都输出相同点序的定长 XYZ。
        row_bytes += np.dtype((np.float32, HOI_POINT_SHAPE)).itemsize
    return max(1, min(len(inputs.candidates), MAX_BATCH_FRAMES, PROCESSING_BYTES // max(1, row_bytes)))


def _frame_batches(reader: RawEpisodeReader, inputs: AlignedRows, features: ObservationFeatures, *, strict: bool):
    """按有效行分批。首张可用图像决定缓冲形状，避免在导出端再推导投影后的分辨率。"""
    candidates = inputs.candidates
    if inputs.camera is None:
        batch_size = _batch_size(inputs, features, {})
        for start in range(0, len(candidates), batch_size):
            yield candidates[start : start + batch_size], {}
        return

    video: dict[str, np.ndarray] = {}
    images = _camera_rows(reader, features, inputs.image_rows[candidates], strict=strict)
    rows: list[int] = []
    # strict 让解码器走到视频末尾。最后一个监督动作之后仍可能有 PTS 不一致的原生帧。
    for row, image in zip(candidates, images, strict=True):
        if image is None:
            inputs.reasons[row] = "pointcloud_invalid"
            continue
        if not video:
            batch_size = _batch_size(inputs, features, image)
            video = {name: np.empty((batch_size, *values.shape), dtype=values.dtype) for name, values in image.items()}
        for name, buffer in video.items():
            buffer[len(rows)] = image[name]
        rows.append(row)
        if len(rows) == batch_size:
            yield np.asarray(rows), video
            rows.clear()
    if rows:
        yield np.asarray(rows), {name: buffer[: len(rows)] for name, buffer in video.items()}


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


def _camera_rows(reader, features, image_rows, *, strict):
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
        image = features.image(frame)
        if image is None and strict:
            raise RawDataError(f"point_cloud unavailable at camera frame {i}")
        pending[i] = image
        while pos < len(image_rows) and image_rows[pos] <= i:
            src = image_rows[pos]
            yield pending.pop(src) if pos == last_use[src] else pending[src]
            pos += 1
