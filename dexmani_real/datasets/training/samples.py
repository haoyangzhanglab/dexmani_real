from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
import numpy as np
from dexmani_real.actions import encode_actions
from dexmani_real.datasets.raw.hoi_annotations import HOIAnnotations
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import RawDataError, checked_joint_positions, raw_input, reject_first, require_raw
from dexmani_real.observations.alignment import ObservationUnavailable, align_observation
from dexmani_real.observations.features import ObservationFeatures, camera_features
from dexmani_real.observations.object_template import transform_task_points
from dexmani_real.observations.spec import CAMERA_PARAMETERS

PROCESSING_BYTES = 16 * 1024 * 1024
MAX_BATCH_FRAMES = 128
IMAGE_WORKERS = 2
POINT_CLOUD_FIELDS = ("point_cloud", "hand_pointcloud", "object_pointcloud")

def _processed_images(frames, features):
    if not (features.spec.depth or features.spec.scene):
        for i, frame in frames:
            yield i, features.image(frame)
        return

    # PyAV 和 HDF5 由主线程顺序读取。只并行处理独立帧，按提交顺序取回。
    pending: deque[tuple[int, Future]] = deque()
    with ThreadPoolExecutor(max_workers=IMAGE_WORKERS, thread_name_prefix="export-image") as pool:
        while True:
            try:
                i, frame = next(frames)
            except (StopIteration, RawDataError) as end:
                # 预读错误不能覆盖前面帧的错误及其 Raw 拍号。
                for index, task in pending:
                    yield index, task.result()
                if isinstance(end, StopIteration):
                    return
                raise

            pending.append((i, pool.submit(features.image, frame)))
            if len(pending) == 2 * IMAGE_WORKERS:
                index, task = pending.popleft()
                yield index, task.result()

class AlignedRows:
    """只为入选的控制拍分配特征。rows 将训练行映射回 Raw，image_rows 指向原始相机帧。"""

    def __init__(
        self, reader: RawEpisodeReader, features: ObservationFeatures,
        rows: np.ndarray, hoi: HOIAnnotations | None, targets: np.ndarray | None,
    ):
        self.reader = reader
        self.features = features
        self.rows = rows
        self.hoi = hoi
        self.targets = targets
        self.batch_size = MAX_BATCH_FRAMES

        spec = features.spec
        ticks = reader.ticks
        streams = {name: reader.stream(name) for name in spec.history_lengths}
        if "arm" in streams:
            hz = reader.parameter("arm", "feedback_hz")
            require_raw(type(hz) in (int, float) and hz == spec.runtime.arm.feedback_hz, "arm feedback_hz mismatch")
        if "camera" in streams:
            require_raw(reader.camera_fps == spec.runtime.camera.fps, "camera fps mismatch")

        hoi_sequences = reader.hoi_camera_sequences(hoi) if spec.hoi else None
        needs_image_rows = spec.needs_images or hoi is not None
        if needs_image_rows:
            self.image_rows = np.empty(len(rows), dtype=np.int64)

        first_seq = {name: int(data["sequence"][0]) for name, data in streams.items()}
        columns: dict[str, np.ndarray] = {}

        def read_range(name, start, stop):
            # Raw 已核对连续序号与冻结范围，文件可能从环形缓冲中间开始。
            offset = first_seq[name]
            return streams[name][max(0, start - offset):stop - offset]

        def check_joint(name, samples):
            # 检查本拍实际使用的插值端点，包括录制首拍之前的历史。
            checked_joint_positions(name, samples, tick)

        # 纯动作和固定标定字段无需逐拍对齐。
        raw_ticks = rows if streams else ()
        for train_row, tick in enumerate(raw_ticks):
            hoi_seq = int(hoi_sequences[tick]) if hoi_sequences is not None else None
            try:
                aligned = align_observation(
                    ticks[tick], spec, read_range,
                    hoi_sequence=hoi_seq,
                    check_joint=check_joint,
                )
            except ObservationUnavailable as exc:
                raise RawDataError(str(exc), tick=int(tick), device="observation") from exc

            if needs_image_rows:
                self.image_rows[train_row] = aligned.image_sequence - first_seq["camera"]

            for key, value in aligned.values.items():
                if key not in columns:
                    columns[key] = np.empty((len(rows), *value.shape), value.dtype)
                columns[key][train_row] = value

        if spec.needs_camera:
            with raw_input():
                for name, vector in camera_features(spec.fields, reader.camera).items():
                    columns[name] = np.broadcast_to(vector, (len(rows), vector.size))

        self.columns = columns

    def _aligned_images(self):
        """按原生顺序解码。多拍可引用同一来源帧，最后一次使用后才释放。"""
        reader = self.reader
        image_rows = self.image_rows
        last_use = np.full(len(reader.stream("camera")), -1, dtype=np.intp)
        np.maximum.at(last_use, image_rows, np.arange(len(image_rows)))
        spec = self.features.spec
        video = reader.iter_camera_frames(needed=last_use >= 0, needs_rgb=spec.needs_rgb, needs_depth=spec.depth or spec.scene)

        pending: dict[int, dict | None] = {}
        train_row = 0
        for frame_idx, image in _processed_images(video, self.features):
            pending[frame_idx] = image

            while train_row < len(image_rows) and image_rows[train_row] <= frame_idx:
                frame_row = image_rows[train_row]
                image = pending.pop(frame_row) if train_row == last_use[frame_row] else pending[frame_row]
                if image is None:
                    raise RawDataError("pointcloud_invalid", tick=int(self.rows[train_row]), device="camera")
                yield image
                train_row += 1

    def _frame_batches(self):
        if not self.features.spec.needs_images:
            for start in range(0, len(self.rows), self.batch_size):
                yield slice(start, start + self.batch_size), {}
            return

        frames = self._aligned_images()
        start = 0
        for first in frames:
            # 同轮图像和采样点云形状固定，首帧决定处理和写盘共用的批次上限。
            if start == 0:
                frame_bytes = sum(array.nbytes for array in first.values())
                self.batch_size = max(1, min(MAX_BATCH_FRAMES, PROCESSING_BYTES // frame_bytes))
            images = [first, *islice(frames, self.batch_size - 1)]
            stop = start + len(images)
            yield slice(start, stop), {key: np.stack([frame[key] for frame in images]) for key in first}
            start = stop

    def batches(self, *, actions, arm_fk):
        """按连续训练行切片，读取原始数据和报告错误时使用 Raw 拍号。"""
        spec = self.features.spec
        reader = self.reader
        hoi = self.hoi

        for batch, block in self._frame_batches():
            raw_ticks = self.rows[batch]
            for name, column in self.columns.items():
                block[name] = column[batch]

            if hoi is not None:
                poses = hoi.poses[self.image_rows[batch]]
                block["object_pointcloud"] = transform_task_points(
                    hoi.template, poses, reader.calibrated_camera.T_xarm_base_from_color,
                )
            elif spec.hoi:
                block["object_pointcloud"] = reader.latest("cloud", raw_ticks)["object_pointcloud"]

            block.update(self.features.measured(block))
            output = {name: block[name] for name in spec.fields}
            if self.targets is not None:
                output.update(encode_actions(self.targets[batch], actions, arm_fk=arm_fk))

            # 相机参数已在 camera_features 转为 float32 后校验，各行只读共享。
            for name, values in output.items():
                if values.dtype.kind == "f" and name not in CAMERA_PARAMETERS:
                    valid = np.isfinite(values).reshape(len(raw_ticks), -1).all(axis=1)
                    reject_first(~valid, f"nonfinite {name}", name, ticks=raw_ticks)
                if name in POINT_CLOUD_FIELDS:
                    has_xyz = values[..., :3].any(axis=(1, 2))
                    reject_first(~has_xyz, "empty point cloud", name, ticks=raw_ticks)

            yield len(raw_ticks), output
