import numpy as np
from more_itertools import constrained_batches, consume
from dexmani_real.actions import encode_actions
from dexmani_real.datasets.raw.hoi_annotations import HOIAnnotations
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import RawDataError, checked_joint_positions, raw_input, reject_first, require_raw
from dexmani_real.geometry.camera import camera_features
from dexmani_real.object_tracking.task import transform_task_points
from dexmani_real.observations.alignment import ObservationUnavailable, align_observation
from dexmani_real.observations.features import ObservationFeatures

PROCESSING_BYTES, MAX_BATCH_FRAMES = 16 * 1024 * 1024, 128

class AlignedRows:
    """只为入选的控制拍分配特征。rows 将训练行映射回 Raw，image_rows 指向原始相机帧。"""
    def __init__(self, reader: RawEpisodeReader, features: ObservationFeatures, rows, hoi: HOIAnnotations | None):
        self.reader, self.features, self.rows, self.hoi = reader, features, rows, hoi
        spec, ticks = features.spec, reader.ticks
        streams = {name: reader.stream(name) for name in spec.history_lengths}
        if "arm" in streams:
            reader.check_arm_rate(spec.runtime.arm.feedback_hz)
        require_raw("camera" not in streams or reader.camera_fps == spec.runtime.camera.fps, "camera fps mismatch")
        anchors = reader.hoi_camera_sequences(hoi) if spec.hoi else None
        first = {name: int(data["sequence"][0]) for name, data in streams.items()}
        columns: dict[str, np.ndarray] = {}
        image_rows = np.empty(len(rows) if "camera" in streams else 0, dtype=np.int64)
        checked_from = {name: int(ticks[name + "_sequence"][0]) for name in streams}

        def read_range(name, start, stop):
            # Raw 已核对连续序号与冻结范围，文件可能从环形缓冲中间开始。
            offset = first[name]
            return streams[name][max(0, start - offset):stop - offset]

        def check_history(name, samples):
            # 首拍冻结序号起已整批验收。仅补查当前拍真正用到的更早样本。
            count = checked_from[name] - int(samples["sequence"][0])
            if count > 0:
                checked_joint_positions(name, samples[:count], lambda _: tick)

        candidates = rows if streams else ()  # 纯动作和固定标定字段无需逐拍对齐。
        for i, tick in enumerate(candidates):
            anchor = int(anchors[tick]) if anchors is not None else None
            try:
                row = align_observation(ticks[tick], spec, read_range, hoi_sequence=anchor, check_joint=check_history)
            except ObservationUnavailable as exc:
                raise RawDataError(str(exc), tick=int(tick), device="observation") from exc
            if row.image_sequence:
                image_rows[i] = row.image_sequence - first["camera"]
            for key, value in row.values.items():
                if key not in columns:
                    columns[key] = np.empty((len(rows), *value.shape), value.dtype)
                columns[key][i] = value
        if spec.needs_camera:
            with raw_input():
                for name, vector in camera_features(spec.fields, reader.camera).items():
                    columns[name] = np.broadcast_to(vector, (len(rows), vector.size))
        self.columns, self.image_rows = columns, image_rows

    def _aligned_images(self):
        """按原生顺序解码。多拍可引用同一来源帧，最后一次使用后才释放。"""
        reader, sources = self.reader, self.image_rows
        last_use = np.full(len(reader.stream("camera")), -1, dtype=np.intp)
        np.maximum.at(last_use, sources, np.arange(len(sources)))
        video = reader.iter_camera_frames(needed=last_use >= 0)

        pending: dict[int, dict | None] = {}
        pos = 0
        for i, frame in enumerate(video):
            if frame is None:
                continue
            pending[i] = self.features.image(frame)
            while pos < len(sources) and sources[pos] <= i:
                src = sources[pos]
                image = pending.pop(src) if pos == last_use[src] else pending[src]
                if image is None:
                    raise RawDataError("pointcloud_invalid", tick=int(self.rows[pos]), device="camera")
                yield image
                pos += 1
        if pos != len(sources):
            raise RawDataError("incomplete camera stream", device="camera")

    def _frame_batches(self):
        if not self.features.spec.needs_images:
            # 即便只导出关节，也要读完整个已录制的视频和深度流。
            if "camera" in self.reader.datasets:
                needed = np.zeros(len(self.reader.stream("camera")), dtype=bool)
                consume(self.reader.iter_camera_frames(needed=needed))
            for start in range(0, len(self.rows), MAX_BATCH_FRAMES):
                yield slice(start, start + MAX_BATCH_FRAMES), {}
            return
        start = 0
        for images in constrained_batches(self._aligned_images(), PROCESSING_BYTES, MAX_BATCH_FRAMES,
                                          lambda frame: sum(a.nbytes for a in frame.values()), strict=False):
            stop = start + len(images)
            yield slice(start, stop), {k: np.stack([frame[k] for frame in images]) for k in images[0]}
            start = stop

    def batches(self, *, actions, arm_fk):
        """按连续训练行切片，读取原始数据和报告错误时使用 Raw 拍号。"""
        spec, reader, hoi = self.features.spec, self.reader, self.hoi
        for batch, block in self._frame_batches():
            rows = self.rows[batch]
            block.update({name: col[batch] for name, col in self.columns.items()})
            if hoi is not None:
                poses = hoi.poses[self.image_rows[batch]]
                block["object_pointcloud"] = transform_task_points(hoi.template, poses,
                                                                   reader.calibrated_camera.T_xarm_base_from_color)
            elif spec.hoi:
                block["object_pointcloud"] = reader.latest("cloud", rows)["object_pointcloud"]
            block.update(self.features.measured(block))
            output = {name: block[name] for name in spec.fields}
            if actions:
                output.update(encode_actions(reader.targets[rows], actions, arm_fk=arm_fk))
            for name, values in output.items():
                if values.dtype.kind == "f":
                    valid = np.isfinite(values).reshape(len(rows), -1).all(axis=1)
                    reject_first(~valid, f"nonfinite {name}", name, ticks=rows)
                if name in ("point_cloud", "hand_pointcloud", "object_pointcloud"):
                    has_xyz = values[..., :3].any(axis=(1, 2))
                    reject_first(~has_xyz, "empty point cloud", name, ticks=rows)
            yield output
