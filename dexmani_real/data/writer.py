"""Raw HDF5 批写入及同步 RGB 视频编码。"""

import json
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import numpy as np

from dexmani_real.data import schema
from dexmani_real.data.schema import rgb_pts, termination_reason
from dexmani_real.robot.xhand.feedback import TACTILE_SCALE_DIVISOR, tactile_validity


class RawWriter:
    def __init__(self, *, control_hz, tactile_max_age_s):
        self.tactile_max_age_s = tactile_max_age_s
        self.control_hz = float(control_hz)
        self.files = ExitStack()
        self.first_control_ns = None
        self.last_rgb_pts: int | None = None
        self.frame_count = 0
        self.segment_lengths: list[int] = []
        self.buffered = 0

    def open(self, path: Path, metadata):
        import av
        import h5py

        self.path = path
        data = self.files.enter_context(h5py.File(path / "data.h5", "w"))
        self.meta = data.create_group("meta")
        self.meta.attrs.update(
            metadata,
            termination_reason="recording_incomplete",
            control_hz=self.control_hz,
            **schema.ACTION_SEMANTICS,
            joint_units="rad",
            **{f"{device}_joint_names": json.dumps(names) for device, names in schema.JOINT_NAMES.items()},
            hand_tactile_finger_order=schema.TACTILE_FINGER_ORDER,
            hand_tactile_scale_divisor=TACTILE_SCALE_DIVISOR,
        )
        vr = schema.VR_DATASET_SPECS if metadata["collection_source"] in ("teleop", "dagger_intervention") else {}
        self.vr_fields = {name: name.removeprefix("vr_") for name in vr}
        height, width = metadata["camera_color_height"], metadata["camera_color_width"]
        columns = (
            schema.ROBOT_DATASET_SPECS
            | vr
            | {"timing/rows": schema.TIMING_ROW_DTYPE, "depth": np.dtype((np.uint16, (height, width)))}
        )
        self.datasets = {}
        for name, dtype in columns.items():
            shape = dtype.shape
            options: dict = {"chunks": (32, *shape)} if name != "timing/rows" else {}
            if name == "depth":
                options = {"chunks": (1, *shape), "compression": "gzip", "compression_opts": 1}
            self.datasets[name] = data.create_dataset(
                name, shape=(0, *shape), maxshape=(None, *shape), dtype=dtype.base, **options
            )
        self.segment_starts = data.create_dataset("timing/segment_starts", (0,), maxshape=(None,), dtype=np.int64)

        # 每列复制一次，批缓冲不持有整份 RGB-D 快照。
        row_bytes = sum(dtype.itemsize for dtype in columns.values())
        batch_size = max(1, min(32, 8 * 1024 * 1024 // row_bytes))
        self.arrays = {name: np.empty(batch_size, dtype) for name, dtype in columns.items()}
        self.video = self.files.enter_context(av.open(str(path / "rgb.mp4"), "w", format="mp4"))
        rate = Fraction(str(self.control_hz)).limit_denominator(1_000_000)
        self.stream = self.video.add_stream("libx264", rate=rate)
        self.stream.width, self.stream.height = width, height
        self.stream.pix_fmt = "yuv444p"
        self.stream.options = {"crf": "18", "preset": "ultrafast"}
        self.stream.codec_context.thread_count = 1
        self.stream.time_base = self.stream.codec_context.time_base = schema.RGB_TIME_BASE
        self.stream.codec_context.open()
        self.video.start_encoding()
        self.files.callback(self._encode, None)  # 先排空编码器，再关闭 MP4 和 HDF5。

    def _encode(self, frame):
        self.video.mux(self.stream.encode(frame))

    def append_frame(self, row, submitted_command, segment_start: bool, action_timing: tuple[int, int]):
        import av

        arm, hand, camera = row.arm[0], row.hand[0], row.camera
        arrays, i = self.arrays, self.buffered
        arrays["arm_qpos"][i] = arm["qpos"]
        arrays["hand_qpos"][i] = hand["qpos"]
        # 只在独占的写入缓冲裁掉失效指尖，排队和编码耗时不计入来源年龄。
        tactile_times = []
        for channel, name in schema.TACTILE_DATASETS.items():
            valid = tactile_validity(
                row.hand, channel, max_age_s=self.tactile_max_age_s, now_ns=row.observation_timestamp_ns
            )
            arrays[name][i] = hand[f"tactile_{channel}"]
            arrays[name][i, ~valid] = np.nan
            tactile_times.append(hand[f"tactile_{channel}_timestamp_ns"].min() if valid.all() else 0)
        arrays["action_arm_joint_target"][i] = np.nan if submitted_command is None else submitted_command.arm_qpos
        arrays["action_hand_joint_target"][i] = np.nan if submitted_command is None else submitted_command.hand_qpos
        for name, key in self.vr_fields.items():
            arrays[name][i] = row.vr[key]
        arrays["depth"][i] = camera["depth"]
        arrays["timing/rows"][i] = (
            row.observation_timestamp_ns,
            row.control_timestamp_ns,
            arm["timestamp_ns"],
            hand["timestamp_ns"],
            *tactile_times,
            camera["timestamp_ns"],
            camera["ring_sequence"],
            *action_timing,
        )
        if self.first_control_ns is None:
            self.first_control_ns = row.control_timestamp_ns
        pts = rgb_pts(row.control_timestamp_ns - self.first_control_ns)
        # FFmpeg 会静默改写超出范围的帧间时长。限制相邻帧，不限制整段时长。
        if self.last_rgb_pts is not None and not 0 < pts - self.last_rgb_pts < 2**31 - 1:
            raise ValueError(f"MP4 cannot represent RGB frame interval: {pts - self.last_rgb_pts} us")
        frame = av.VideoFrame.from_ndarray(camera["rgb"], format="rgb24")
        frame.pts = pts
        frame.time_base = schema.RGB_TIME_BASE
        self._encode(frame)
        self.last_rgb_pts = pts
        if segment_start:
            self.segment_starts.resize(len(self.segment_starts) + 1, axis=0)
            self.segment_starts[-1] = self.frame_count + self.buffered
        self.buffered += 1
        if self.buffered == len(self.arrays["timing/rows"]):
            self.flush()

    def flush(self):
        if not self.buffered:
            return
        # 写入前清空计数，失败后不能重试并重复追加部分数据。
        count, self.buffered = self.buffered, 0
        end = self.frame_count + count
        for name, dataset in self.datasets.items():
            dataset.resize(end, axis=0)
            dataset[self.frame_count : end] = self.arrays[name][:count]
        self.frame_count = end

    def finish(self, reason: str | None, *, recording_truncated_reason=None, xhand_crc_counts: dict[str, int]):
        reason = termination_reason(reason, self.path)
        self.flush()
        # 只在写完后由实际落盘边界计算，重复断段或未入队的行不产生空段。
        self.segment_lengths = np.diff(self.segment_starts[:], append=self.frame_count).tolist()
        if recording_truncated_reason is not None:
            self.meta.attrs["recording_truncated_reason"] = recording_truncated_reason
        if xhand_crc_counts:
            self.meta.attrs["xhand_crc_counts_json"] = json.dumps(xhand_crc_counts)
        # 关闭资源成功与否由 recorder 监督方确认，元数据本身不代表已发布。
        self.meta.attrs["termination_reason"] = reason

    def close(self):
        self.arrays = {}
        self.files.close()
