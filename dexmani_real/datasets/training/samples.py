from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import numpy as np
from dexmani_real.actions import encode_actions
from dexmani_real.datasets.raw.hoi_annotations import HOIAnnotations
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import RawDataError, checked_joint_positions, raw_input, reject_first, require_raw
from dexmani_real.observations.alignment import ObservationUnavailable, align_observation
from dexmani_real.observations.features import ObservationFeatures, camera_features
from dexmani_real.observations.object_template import transform_task_points
from dexmani_real.observations.spec import HAND_SAMPLE_FIELDS, IMAGE_FIELDS, POINT_CLOUD_FIELDS, aligned_columns

PROCESSING_BYTES = 16 * 1024 * 1024
MAX_BATCH_FRAMES = 128
IMAGE_WORKERS = 2

def _processed_images(reader, features, needed):
    # 物体点云可从跟踪结果恢复，无需解码原生深度。
    needs_depth = features.projector is not None
    frames = reader.iter_camera_frames(
        needed=needed,
        needs_rgb=features.spec.needs_rgb,
        needs_depth=needs_depth,
    )
    if not needs_depth:
        # 只有深度更新时，沿用上一次的彩色校正结果，仍逐行返回原帧组。
        numbers = reader.stream("camera")["color_frame_number"]
        last_number = None
        for frame_row, frame in frames:
            if numbers[frame_row] != last_number:
                last_number = numbers[frame_row]
                image = features.image(frame)
            yield frame_row, image
        return

    # PyAV 和 HDF5 由主线程顺序读取。只并行处理独立帧，按提交顺序取回。
    pending: deque[tuple[int, Future]] = deque()
    with ThreadPoolExecutor(max_workers=IMAGE_WORKERS, thread_name_prefix="export-image") as pool:
        while True:
            try:
                frame_row, frame = next(frames)
            except (StopIteration, RawDataError) as end:
                # 预读错误不能覆盖前面帧的错误及其 Raw 拍号。
                for pending_row, task in pending:
                    yield pending_row, task.result()
                if isinstance(end, StopIteration):
                    return
                raise

            pending.append((frame_row, pool.submit(features.image, frame)))
            if len(pending) == 2 * IMAGE_WORKERS:
                pending_row, task = pending.popleft()
                yield pending_row, task.result()

class AlignedRows:
    """只为入选的控制拍分配特征。rows 将训练行映射回 Raw，image_rows 指向原始相机帧。"""

    def __init__(
        self,
        reader: RawEpisodeReader,
        features: ObservationFeatures,
        rows: np.ndarray,
        hoi: HOIAnnotations | None,
        targets: np.ndarray | None,
    ):
        self.reader = reader
        self.features = features
        self.rows = rows
        self.hoi = hoi
        self.targets = targets

        spec = features.spec
        ticks = reader.ticks
        if "arm" in spec.history_lengths:
            arm_hz = reader.parameter("arm", "feedback_hz")
            require_raw(
                type(arm_hz) in (int, float) and arm_hz == spec.runtime.arm.feedback_hz,
                "arm feedback_hz mismatch",
            )
        if spec.camera_clock:
            require_raw(reader.camera_fps == spec.runtime.camera.fps, "camera fps mismatch")

        hoi_sequences = reader.hoi_camera_sequences(hoi) if spec.hoi else None
        columns: dict[str, np.ndarray] = {}
        self.timing: dict[str, np.ndarray] = {}
        timing_keys = aligned_columns(spec.fields)
        if timing_keys:
            self.timing["cutoff_ns"] = ticks["cutoff_ns"][rows]
            for key in timing_keys:
                self.timing[key] = np.empty(len(rows), dtype=np.int64)

        def check_joint(name, samples):
            # 检查本拍实际使用的插值端点，包括录制首拍之前的历史。
            checked_joint_positions(name, samples, raw_tick)

        # 仅导出动作或固定标定时，无需读取逐拍观测历史。
        raw_ticks = rows if timing_keys else ()
        for train_row, raw_tick in enumerate(raw_ticks):
            hoi_seq = int(hoi_sequences[raw_tick]) if hoi_sequences is not None else None
            try:
                aligned = align_observation(
                    ticks[raw_tick], spec, reader.read_range,
                    hoi_sequence=hoi_seq,
                    check_joint=check_joint,
                    calibration=reader.calibration,
                )
            except ObservationUnavailable as exc:
                raise RawDataError(str(exc), tick=int(raw_tick), device="observation") from exc

            for key in timing_keys:
                self.timing[key][train_row] = getattr(aligned, key)
            for key, value in aligned.values.items():
                if key not in columns:
                    columns[key] = np.empty((len(rows), *value.shape), value.dtype)
                columns[key][train_row] = value

        if spec.needs_images or hoi is not None:
            self.image_rows = self.timing["image_sequence"] - reader.stream("camera")["sequence"][0]

        if spec.tactile_fields:
            hand = reader.stream("hand")
            hand_rows = self.timing["hand_sample_sequence"] - hand["sequence"][0]
            for channel in spec.tactile_fields.values():
                clock = f"tactile_{channel}_timestamp_ns"
                # 逐指时钟不晚于已验收的手部反馈，可直接按 int64 纳秒读取。
                self.timing[clock] = hand[clock].view(np.int64)[hand_rows]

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

        pending: dict[int, dict | None] = {}
        train_row = 0
        for frame_idx, image in _processed_images(reader, self.features, last_use >= 0):
            pending[frame_idx] = image

            while train_row < len(image_rows) and image_rows[train_row] <= frame_idx:
                frame_row = image_rows[train_row]
                image = pending.pop(frame_row) if train_row == last_use[frame_row] else pending[frame_row]
                if image is None:
                    raise RawDataError("pointcloud_invalid", tick=int(self.rows[train_row]), device="camera")
                yield image
                train_row += 1

    def image_batches(self):
        """顺序解码到一个批次缓冲。写入方须在取下一批前同步消费当前视图。"""
        start = 0
        for row, image in enumerate(self._aligned_images()):
            if row == 0:
                frame_bytes = sum(array.nbytes for array in image.values())
                self.image_batch_size = max(1, min(MAX_BATCH_FRAMES, PROCESSING_BYTES // frame_bytes))
                capacity = min(self.image_batch_size, len(self.rows))
                buffer = {
                    key: np.empty((capacity, *value.shape), value.dtype)
                    for key, value in image.items()
                }

            for key, column in buffer.items():
                column[row - start] = image[key]

            stop = row + 1
            if stop - start < capacity and stop < len(self.rows):
                continue
            block = {key: column[:stop - start] for key, column in buffer.items()}
            self._validate(block, self.rows[start:stop])
            yield stop - start, block
            start = stop

    def batches(self, *, actions, arm_fk, offset):
        """按全局块边界写入状态、动作和时间。报错时始终使用 Raw 拍号。"""
        spec = self.features.spec
        reader = self.reader
        hoi = self.hoi
        fields = [key for key in spec.fields if key not in IMAGE_FIELDS]
        start = 0
        while start < len(self.rows):
            stop = min(len(self.rows), start + MAX_BATCH_FRAMES - (offset + start) % MAX_BATCH_FRAMES)
            batch = slice(start, stop)
            raw_ticks = self.rows[batch]

            block = {key: column[batch] for key, column in self.columns.items()}
            if spec.needs_hand_sample:
                sequences = self.timing["hand_sample_sequence"][batch]
                block.update(self.features.hand_samples(reader.stream("hand"), sequences, reader.calibration))

            if hoi is not None:
                poses = hoi.poses[self.image_rows[batch]]
                block["object_pointcloud"] = transform_task_points(
                    hoi.template, poses, reader.calibrated_camera.T_xarm_base_from_color,
                )
            elif spec.hoi:
                block["object_pointcloud"] = reader.latest("cloud", raw_ticks)["object_pointcloud"]

            block.update(self.features.measured(block))
            output = {name: block[name] for name in fields}
            if self.targets is not None:
                output.update(encode_actions(self.targets[batch], actions, arm_fk=arm_fk))

            self._validate(output, raw_ticks)
            output.update({name: column[batch] for name, column in self.timing.items()})
            yield len(raw_ticks), output
            start = stop

    def _validate(self, output, raw_ticks):
        # 原始列、关节目标和计数偏置已在读取时校验。
        for name, values in output.items():
            if name in self.columns or name in HAND_SAMPLE_FIELDS or name in ("joint_state", "action"):
                continue

            # 离线 HOI 变换已检查坐标，直接录制的点云仍需检查。
            if values.dtype.kind == "f" and not (name == "object_pointcloud" and self.hoi is not None):
                valid = np.isfinite(values).reshape(len(raw_ticks), -1).all(axis=1)
                reject_first(~valid, f"nonfinite {name}", name, ticks=raw_ticks)
            if name in POINT_CLOUD_FIELDS:
                has_xyz = values[..., :3].any(axis=(1, 2))
                reject_first(~has_xyz, "empty point cloud", name, ticks=raw_ticks)
