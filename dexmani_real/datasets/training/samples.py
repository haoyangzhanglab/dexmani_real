import numpy as np
from more_itertools import constrained_batches
from dexmani_real.actions import encode_actions
from dexmani_real.datasets.raw import rgbd
from dexmani_real.datasets.raw.hoi_annotations import HOIAnnotations
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.object_tracking.task import transform_task_points
from dexmani_real.observations.alignment import ObservationUnavailable, align_observation
from dexmani_real.observations.features import ObservationFeatures

PROCESSING_BYTES, MAX_BATCH_FRAMES = 16 * 1024 * 1024, 128

class AlignedRows:
    """一轮数据的观测对齐结果。图像延迟到实际写入批次时解码。"""
    def __init__(self, reader: RawEpisodeReader, features: ObservationFeatures, reasons, hoi: HOIAnnotations | None):
        self.reader, self.features, self.reasons, self.hoi = reader, features, reasons, hoi
        spec, runtime = features.spec, features.runtime
        ticks, streams = reader.ticks, {name: reader.stream(name) for name in spec.streams}
        if "arm" in streams:
            reader.check_arm_rate(runtime.arm.feedback_hz)
        require_raw("camera" not in streams or reader.camera_fps == runtime.camera.fps, "camera fps mismatch")
        anchors = reader.hoi_camera_sequences(hoi) if spec.hoi else None
        first_image = int(streams["camera"]["sequence"][0]) if "camera" in streams else 0
        columns: dict[str, np.ndarray] = {}
        image_rows = np.full(len(ticks), -1, dtype=np.int64)
        candidates = np.flatnonzero(reasons == "") if streams else ()  # 纯动作和固定标定字段无需逐拍对齐。
        for i in candidates:
            anchor = int(anchors[i]) if anchors is not None else None
            try:
                row = align_observation(ticks[i], streams, spec, runtime, hoi_sequence=anchor)
            except ObservationUnavailable as exc:
                reasons[i] = str(exc)
                continue
            image_rows[i] = row.image_sequence - first_image if row.image_sequence else -1
            for key, value in row.values.items():
                if key not in columns:
                    columns[key] = np.empty((len(ticks), *value.shape), value.dtype)
                columns[key][i] = value
        camera = None
        if spec.needs_images:
            camera = (reader.calibrated_camera
                      if spec.cloud_field else reader.read_camera(include_depth=spec.depth, include_extrinsics=False))
        for name, vector in rgbd.camera_parameters(reader.meta, spec.fields, camera).items():
            columns[name] = np.broadcast_to(vector, (reader.num_ticks, vector.size))
        self.camera, self.columns, self.image_rows = camera, columns, image_rows

    def _aligned_images(self, rows):
        """按原生顺序解码，按控制拍输出。回补可能跨批引用旧帧，最后一次使用后才释放。"""
        reader, features = self.reader, self.features
        sources = self.image_rows[rows]
        last_use = np.full(len(reader.stream("camera")), -1, dtype=np.intp)
        np.maximum.at(last_use, sources, np.arange(len(rows)))
        needed = last_use >= 0
        if features.spec.needs_rgb:
            video = reader.iter_camera_frames(include_depth=features.projector is not None, needed=needed)
            frames = ((i, frame) for i, frame in enumerate(video) if frame is not None)
        else:
            depth = reader.depth_frames
            frames = ((i, {"depth": depth[i]}) for i in np.flatnonzero(needed))

        pending: dict[int, dict | None] = {}
        pos = 0
        for i, frame in frames:
            pending[i] = features.image(frame)
            while pos < len(rows) and sources[pos] <= i:
                row, src = rows[pos], sources[pos]
                image = pending.pop(src) if pos == last_use[src] else pending[src]
                if image is None:
                    self.reasons[row] = "pointcloud_invalid"
                else:
                    yield row, image
                pos += 1
        if pos != len(rows):
            raise ValueError("incomplete camera stream")

    def frame_batches(self):
        rows = np.flatnonzero(self.reasons == "")
        if self.camera is None or not rows.size:
            for start in range(0, len(rows), MAX_BATCH_FRAMES):
                yield rows[start:start + MAX_BATCH_FRAMES], {}
            return
        for batch in constrained_batches(self._aligned_images(rows), PROCESSING_BYTES, MAX_BATCH_FRAMES,
                                         lambda item: sum(a.nbytes for a in item[1].values()), strict=False):
            indices, images = zip(*batch, strict=True)
            yield np.asarray(indices), {k: np.stack([frame[k] for frame in images]) for k in images[0]}

    def feature_batch(self, rows, block, *, actions, arm_fk):
        """按相同的行号取全部模态，原始行错误和特征计算错误分开处理。"""
        spec, reader, hoi = self.features.spec, self.reader, self.hoi
        block.update({name: col[rows] for name, col in self.columns.items()})
        if hoi is not None:
            block["object_pointcloud"] = transform_task_points(hoi.template, hoi.poses[self.image_rows[rows]],
                                                               reader.calibrated_camera.T_xarm_base_from_color)
        elif spec.hoi:
            block["object_pointcloud"] = reader.latest("cloud", rows)["object_pointcloud"]
            check_finite("object_pointcloud", block["object_pointcloud"], rows)
        for name in spec.fk_inputs:
            check_finite(name, block[name], rows)
        block.update(self.features.measured(block))
        output = {name: block[name] for name in spec.fields}
        if actions:
            output.update(encode_actions(reader.targets[rows], actions, arm_fk=arm_fk))
        for name, values in output.items():
            # 相机参数在广播前检查，物体点云在读取或变换时检查。
            if values.dtype.kind == "f" and name not in ("camera_intrinsic", "camera_extrinsic", "object_pointcloud"):
                error = RawDataError if name in spec.tactile_fields or name == "joint_state" else ValueError
                check_finite(f"canonical {name}", values, rows, error=error)
            if name in ("point_cloud", "hand_pointcloud", "object_pointcloud"):
                has_xyz = values[..., :3].any(axis=(1, 2))
                if not has_xyz.all():
                    raise ValueError(f"canonical {name}: all XYZ are zero at row {rows[has_xyz.argmin()]}")
        return output

def check_finite(name, values, rows, *, error=RawDataError):
    valid = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    if not valid.all():
        raise error(f"{name}: nonfinite values at row {rows[valid.argmin()]}")
