"""Raw HDF5 批写入及同步 RGB 视频编码。"""

from __future__ import annotations

import json
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import numpy as np

from dexmani_real.data.raw import (
    ACTION_SEMANTICS,
    RGB_TIME_BASE,
    ROBOT_DATASET_SPECS,
    TACTILE_FINGER_ORDER,
    TIMING_ROW_DTYPE,
    VR_DATASET_SPECS,
    rgb_pts,
    termination_reason,
)
from dexmani_real.robot.model import (
    XARM7_JOINT_NAMES,
    XHAND_SDK_JOINT_NAMES,
    XHAND_TACTILE_SCALE_DIVISOR,
)


class RawWriter:
    def __init__(self, *, control_hz):
        self.control_hz = float(control_hz)
        self.files = ExitStack()
        self.first_control_ns = None
        self.last_rgb_pts: int | None = None
        self.frame_count = 0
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
            **ACTION_SEMANTICS,
            joint_units="rad",
            arm_joint_names=json.dumps(XARM7_JOINT_NAMES),
            hand_joint_names=json.dumps(XHAND_SDK_JOINT_NAMES),
            hand_tactile_finger_order=TACTILE_FINGER_ORDER,
            hand_tactile_scale_divisor=XHAND_TACTILE_SCALE_DIVISOR,
        )
        vr = VR_DATASET_SPECS if metadata["collection_source"] in ("teleop", "dagger_intervention") else {}
        self.vr_fields = {name: name.removeprefix("vr_") for name in vr}
        self.datasets = {
            name: data.create_dataset(
                name,
                shape=(0, *tail_shape),
                maxshape=(None, *tail_shape),
                chunks=(32, *tail_shape),
                dtype=dtype,
            )
            for name, (tail_shape, dtype) in (ROBOT_DATASET_SPECS | vr).items()
        }
        timing = data.create_group("timing")
        self.datasets["timing/rows"] = timing.create_dataset(
            "rows", shape=(0,), maxshape=(None,), dtype=TIMING_ROW_DTYPE
        )
        self.segment_starts = timing.create_dataset(
            "segment_starts", shape=(0,), maxshape=(None,), dtype=np.int64,
        )
        height, width = metadata["camera_color_height"], metadata["camera_color_width"]
        self.datasets["depth"] = data.create_dataset(
            "depth",
            shape=(0, height, width),
            maxshape=(None, height, width),
            chunks=(1, height, width),
            dtype=np.uint16,
            compression="gzip",
            compression_opts=1,
        )
        # 每列复制一次，批缓冲不持有整份 RGB-D 快照。
        row_bytes = sum(
            int(np.prod(dataset.shape[1:])) * dataset.dtype.itemsize
            for dataset in self.datasets.values()
        )
        batch_size = max(1, min(32, 8 * 1024 * 1024 // row_bytes))
        self.arrays = {
            name: np.empty((batch_size, *dataset.shape[1:]), dtype=dataset.dtype)
            for name, dataset in self.datasets.items()
        }
        self.video = self.files.enter_context(av.open(str(path / "rgb.mp4"), "w", format="mp4"))
        rate = Fraction(str(self.control_hz)).limit_denominator(1_000_000)
        self.stream = self.video.add_stream("libx264", rate=rate)
        self.stream.width, self.stream.height = width, height
        self.stream.pix_fmt = "yuv444p"
        self.stream.options = {"crf": "18", "preset": "ultrafast"}
        self.stream.codec_context.thread_count = 1
        self.stream.time_base = self.stream.codec_context.time_base = RGB_TIME_BASE
        self.stream.codec_context.open()
        self.video.start_encoding()
        self.files.callback(self._encode, None)  # 先排空编码器，再关闭 MP4 和 HDF5。

    def _encode(self, frame):
        for packet in self.stream.encode(frame):
            self.video.mux(packet)

    def append_frame(self, row, submitted_command, segment_start: bool, action_timing: tuple[int, int]):
        import av

        arm, hand, camera = row.arm[0], row.hand[0], row.camera
        arrays, i = self.arrays, self.buffered
        arrays["arm_qpos"][i] = arm["qpos"]
        arrays["hand_qpos"][i] = hand["qpos"]
        arrays["hand_contact"][i] = hand["tactile_aggregate"]
        arrays["hand_tactile_force"][i] = hand["tactile_dense"]
        if submitted_command is None:
            arrays["action_arm_joint_target"][i] = arrays["action_hand_joint_target"][i] = np.nan
        else:
            arrays["action_arm_joint_target"][i] = submitted_command.arm_qpos
            arrays["action_hand_joint_target"][i] = submitted_command.hand_qpos
        for name, key in self.vr_fields.items():
            arrays[name][i] = row.vr[key]
        arrays["depth"][i] = camera["depth"]
        arrays["timing/rows"][i] = (
            row.observation_timestamp_ns, row.control_timestamp_ns, arm["timestamp_ns"], hand["timestamp_ns"],
            hand["tactile_aggregate_timestamp_ns"].min(), hand["tactile_dense_timestamp_ns"].min(),
            camera["timestamp_ns"], camera["ring_sequence"], *action_timing,
        )
        if self.first_control_ns is None:
            self.first_control_ns = row.control_timestamp_ns
        pts = rgb_pts(row.control_timestamp_ns - self.first_control_ns)
        # FFmpeg 会静默改写超出范围的帧间时长。限制相邻帧，不限制整段时长。
        if self.last_rgb_pts is not None and not 0 < pts - self.last_rgb_pts < 2**31 - 1:
            raise ValueError(f"MP4 cannot represent RGB frame interval: {pts - self.last_rgb_pts} us")
        frame = av.VideoFrame.from_ndarray(camera["rgb"], format="rgb24")
        frame.pts = pts
        frame.time_base = RGB_TIME_BASE
        self._encode(frame)
        self.last_rgb_pts = pts
        if segment_start:
            count = len(self.segment_starts)
            self.segment_starts.resize(count + 1, axis=0)
            self.segment_starts[count] = self.frame_count + self.buffered
        self.buffered += 1
        if self.buffered == len(self.arrays["timing/rows"]):
            self.flush()

    def flush(self):
        if not self.buffered:
            return
        # 写入前清空计数，失败后不能重试并重复追加部分数据。
        count, self.buffered = self.buffered, 0
        end = self.frame_count + count
        for name, values in self.arrays.items():
            self.datasets[name].resize(end, axis=0)
            self.datasets[name][self.frame_count : end] = values[:count]
        self.frame_count = end

    def finish(self, reason: str | None, *, recording_truncated_reason=None, xhand_crc_counts: dict[str, int]):
        reason = termination_reason(reason, self.path)
        self.flush()
        if recording_truncated_reason is not None:
            self.meta.attrs["recording_truncated_reason"] = recording_truncated_reason
        if xhand_crc_counts:
            self.meta.attrs["xhand_crc_counts_json"] = json.dumps(xhand_crc_counts)
        # 关闭资源成功与否由 recorder 监督方确认，元数据本身不代表已发布。
        self.meta.attrs["termination_reason"] = reason

    def close(self):
        self.arrays = {}
        self.files.close()
