"""深度逐帧压缩，低维数据按块写入，RGB 按控制时间编码。"""

import json
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import numpy as np

from dexmani_real.devices.hand.feedback import TACTILE_SCALE_DIVISOR
from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.storage import schema
from dexmani_real.storage.schema import rgb_pts, termination_reason

CHUNK_ROWS = 32


class RawWriter:
    def __init__(self, *, control_hz):
        self.control_hz = float(control_hz)
        self.files = ExitStack()
        self.first_control_ns = None
        self.last_rgb_pts: int | None = None
        self.frame_count = 0  # 所有列均已写入的行数
        self._buffered = 0
        self.segment_starts: list[int] = []

    def open(self, path: Path, metadata):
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
        self.hand_enabled = metadata["hand_enabled"]
        self.camera_enabled = "camera_color_width" in metadata
        columns = schema.BASE_DATASET_SPECS | vr
        if not self.hand_enabled:
            for name in (*schema.JOINT_COLUMNS["hand"], *schema.TACTILE_DATASETS.values()):
                del columns[name]
        if not self.camera_enabled:
            del columns["timestamps/rgbd"]
        self.datasets = {
            name: self.data.create_dataset(
                schema.dataset_path(name),
                shape=(0, *dtype.shape),
                maxshape=(None, *dtype.shape),
                dtype=dtype.base,
                chunks=(CHUNK_ROWS, *dtype.shape),
            )
            for name, dtype in columns.items()
        }
        self.arrays = {name: np.empty(CHUNK_ROWS, dtype) for name, dtype in columns.items()}
        if not self.camera_enabled:
            return
        import av

        if metadata["camera_payload_mode"] != NATIVE_RGBD:
            raise ValueError("RGB-D recording requires native depth")
        height, width = metadata["camera_depth_height"], metadata["camera_depth_width"]
        self.depth = self.data.create_dataset(
            "observations/depth",
            shape=(0, height, width),
            maxshape=(None, height, width),
            dtype=np.uint16,
            chunks=(1, height, width),
            shuffle=True,
            compression="gzip",
            compression_opts=1,
        )
        self.video = self.files.enter_context(av.open(str(path / "rgb.mp4"), "w", format="mp4"))
        rate = Fraction(str(self.control_hz)).limit_denominator(1_000_000)
        self.stream = self.video.add_stream("libx264", rate=rate)
        self.stream.width, self.stream.height = metadata["camera_color_width"], metadata["camera_color_height"]
        self.stream.pix_fmt = "yuv444p"
        self.stream.options = {"crf": "18", "preset": "ultrafast"}
        self.stream.codec_context.thread_count = 1
        self.stream.time_base = self.stream.codec_context.time_base = schema.RGB_TIME_BASE
        self.stream.codec_context.open()
        self.video.start_encoding()
        self.files.callback(self._encode, None)  # 先排空编码器，再关闭 MP4 和 HDF5。

    def _encode(self, frame):
        self.video.mux(self.stream.encode(frame))

    def append_frame(self, row, submission, segment_start: bool, resend: bool, hand_mapping):
        arm, camera = row.arm[0], row.camera
        arrays, i = self.arrays, self._buffered
        index = self.frame_count + i
        arrays["arm_qpos"][i] = arm["qpos"]
        event = arrays["events"][i]
        event["sdk_started_ns"] = event["hand_confirmed_ns"] = 0
        event["overcurrent"] = False
        event["overcurrent_joint_mask"] = False
        event["sdk_codes"].fill(-1)
        event["hand_mapping"] = hand_mapping or ""
        tactile_times = []
        hand_ns = 0
        if self.hand_enabled:
            hand = row.hand[0]
            hand_ns = hand["timestamp_ns"]
            arrays["hand_qpos"][i] = hand["qpos"]
            for channel, name in schema.TACTILE_DATASETS.items():
                arrays[name][i] = hand[f"tactile_{channel}"]
                tactile_times.append(hand[f"tactile_{channel}_timestamp_ns"])
            event["overcurrent"] = hand["overcurrent"]
            event["overcurrent_joint_mask"] = hand["overcurrent_joint_mask"]
            arrays["action_hand_joint_target"][i] = np.nan
        else:
            tactile_times = [0] * len(schema.TACTILE_DATASETS)
        if submission is None:
            event["kind"] = "wait"
            arrays["action_arm_joint_target"][i] = np.nan
            action_timing = (0, 0)
        else:
            event["kind"] = "resend" if resend else "new"
            action_timing = submission.action_timing
            for attempt, write in enumerate(submission.hand_writes):
                event["sdk_codes"][attempt] = write.return_code
            arrays["action_arm_joint_target"][i] = submission.command.arm_qpos
            if self.hand_enabled:
                arrays["action_hand_joint_target"][i] = submission.command.hand_qpos
                event["sdk_started_ns"] = submission.hand_writes[-1].started_ns
                event["hand_confirmed_ns"] = submission.hand_confirmed_ns
        for name, key in self.vr_fields.items():
            arrays[name][i] = row.vr[key]

        arrays["timestamps/rows"][i] = (
            row.observation_timestamp_ns,
            row.control_timestamp_ns,
            arm["timestamp_ns"],
            hand_ns,
            *tactile_times,
            camera["timestamp_ns"] if self.camera_enabled else 0,
            camera["sequence_id"] if self.camera_enabled else 0,
            *action_timing,
        )
        if self.camera_enabled:
            arrays["timestamps/rgbd"][i] = (camera["rgb_timestamp_ns"], camera["depth_timestamp_ns"])
            self.write_camera(camera, row.control_timestamp_ns, index, i)
        if segment_start:
            self.segment_starts.append(index)
        self._buffered += 1
        if self._buffered == CHUNK_ROWS:
            self._write_columns()

    def write_camera(self, camera, control_ns, index, i):
        import av

        depth = camera["depth"]
        if depth.dtype != np.uint16 or depth.shape != self.depth.shape[1:]:
            raise ValueError("Raw depth must be native uint16 matching depth intrinsics")
        if camera["rgb"].shape != (self.stream.height, self.stream.width, 3):
            raise ValueError("Raw RGB must match color intrinsics")
        if self.first_control_ns is None:
            self.first_control_ns = control_ns
        pts = rgb_pts(control_ns - self.first_control_ns)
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
        self.depth[index] = depth

    def _write_columns(self):
        if not self._buffered:
            return
        start, end = self.frame_count, self.frame_count + self._buffered
        if self.camera_enabled and self._buffered < CHUNK_ROWS:
            self.depth.resize(end, axis=0)
        for name, dataset in self.datasets.items():
            dataset.resize(end, axis=0)
            dataset[start:end] = self.arrays[name][: self._buffered]
        self.frame_count = end
        self._buffered = 0

    def finish(self, reason: str | None, *, takes, recording_truncated_reason=None):
        reason = termination_reason(reason, self.path)
        self._write_columns()
        self.data.create_dataset("segment_starts", data=self.segment_starts, dtype=np.int64)
        published = self.datasets["timestamps/rows"]["action_arm_publish_ns"]
        self.data.create_dataset(
            "timestamps/arm_taken_ns",
            data=np.array([takes.get(int(t), -1) if t else -1 for t in published], dtype=np.int64),
        )
        metadata = self.data["meta"].attrs
        if recording_truncated_reason is not None:
            metadata["recording_truncated_reason"] = recording_truncated_reason
        # 关闭资源成功与否由 recorder 监督方确认，元数据本身不代表已发布。
        metadata["termination_reason"] = reason

    def close(self):
        self.arrays = {}
        self.files.close()
