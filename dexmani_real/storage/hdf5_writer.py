"""深度逐帧压缩，低维数据按块写入，RGB 按控制时间编码。"""

import json
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import numpy as np

from dexmani_real.devices.hand.feedback import TACTILE_SCALE_DIVISOR, tactile_validity
from dexmani_real.storage import schema
from dexmani_real.storage.schema import rgb_pts, termination_reason

CHUNK_ROWS = 32


class RawWriter:
    def __init__(self, *, control_hz, tactile_max_age_s):
        self.tactile_max_age_s = tactile_max_age_s
        self.control_hz = float(control_hz)
        self.files = ExitStack()
        self.first_control_ns = None
        self.last_rgb_pts: int | None = None
        self.frame_count = 0  # 所有列均已写入的行数
        self._buffered = 0
        self.segment_starts: list[int] = []
        self.segment_lengths: list[int] = []

    def open(self, path: Path, metadata):
        import av
        import h5py

        self.path = path
        self.data = self.files.enter_context(h5py.File(path / "data.h5", "w"))
        self.data.create_group("meta").attrs.update(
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
        self.depth = self.data.create_dataset(
            "depth",
            shape=(0, height, width),
            maxshape=(None, height, width),
            dtype=np.uint16,
            chunks=(1, height, width),
            shuffle=True,
            compression="gzip",
            compression_opts=1,
        )
        columns = schema.BASE_DATASET_SPECS | vr
        self.datasets = {
            name: self.data.create_dataset(
                name,
                shape=(0, *dtype.shape),
                maxshape=(None, *dtype.shape),
                dtype=dtype.base,
                chunks=(CHUNK_ROWS, *dtype.shape),
            )
            for name, dtype in columns.items()
        }
        self.arrays = {name: np.empty(CHUNK_ROWS, dtype) for name, dtype in columns.items()}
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

    def append_frame(self, row, submission, *, segment_start: bool, resend: bool):
        import av

        arm, hand, camera = row.arm[0], row.hand[0], row.camera
        arrays, i = self.arrays, self._buffered
        index = self.frame_count + i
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
        event = arrays["action_events"][i]
        event["overcurrent"] = hand["overcurrent"]
        event["overcurrent_joint_mask"] = hand["overcurrent_joint_mask"]
        event["sdk_codes"].fill(-1)
        if submission is None:
            event["kind"] = "wait"
            arrays["action_arm_joint_target"][i] = np.nan
            arrays["action_hand_joint_target"][i] = np.nan
            action_timing = (0, 0)
        else:
            event["kind"] = "resend" if resend else "new"
            for attempt, write in enumerate(submission.hand_writes):
                event["sdk_codes"][attempt] = write.return_code
            arrays["action_arm_joint_target"][i] = submission.command.arm_qpos
            arrays["action_hand_joint_target"][i] = submission.command.hand_qpos
            action_timing = submission.action_timing
        for name, key in self.vr_fields.items():
            arrays[name][i] = row.vr[key]
        arrays["timing/rgbd"][i] = (camera["rgb_timestamp_ns"], camera["depth_timestamp_ns"])
        arrays["timing/rows"][i] = (
            row.observation_timestamp_ns,
            row.control_timestamp_ns,
            arm["timestamp_ns"],
            hand["timestamp_ns"],
            *tactile_times,
            camera["timestamp_ns"],
            camera["sequence_id"],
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
        # 只按块扩展 HDF5，深度仍逐帧写入，无需缓存整块图像。
        if i == 0:
            self.depth.resize(index + CHUNK_ROWS, axis=0)
        self.depth[index] = camera["depth"]
        if segment_start:
            self.segment_starts.append(index)
        self._buffered += 1
        if self._buffered == CHUNK_ROWS:
            self._write_columns()

    def _write_columns(self):
        if not self._buffered:
            return
        start, end = self.frame_count, self.frame_count + self._buffered
        if self._buffered < CHUNK_ROWS:
            self.depth.resize(end, axis=0)
        for name, dataset in self.datasets.items():
            dataset.resize(end, axis=0)
            dataset[start:end] = self.arrays[name][: self._buffered]
        self.frame_count = end
        self._buffered = 0

    def finish(self, reason: str | None, *, recording_truncated_reason=None):
        reason = termination_reason(reason, self.path)
        self._write_columns()
        self.data.create_dataset("timing/segment_starts", data=self.segment_starts, dtype=np.int64)
        self.segment_lengths = np.diff(self.segment_starts, append=self.frame_count).tolist()
        metadata = self.data["meta"].attrs
        if recording_truncated_reason is not None:
            metadata["recording_truncated_reason"] = recording_truncated_reason
        # 关闭资源成功与否由 recorder 监督方确认，元数据本身不代表已发布。
        metadata["termination_reason"] = reason

    def close(self):
        self.arrays = {}
        self.files.close()
