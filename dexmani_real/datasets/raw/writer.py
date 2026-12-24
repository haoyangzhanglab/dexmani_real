"""写入原生设备流。控制拍和提交结果在停机后一次写入。"""

import json
from contextlib import ExitStack
from pathlib import Path
from typing import cast

import h5py
import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.actions import ACTION_SEMANTICS
from dexmani_real.datasets.raw import rgbd, schema
from dexmani_real.observations.snapshot import TICK_DTYPE
from dexmani_real.robots.commands import CommandSubmission
from dexmani_real.robots.xhand.feedback import TACTILE_SCALE_DIVISOR


def command_rows(commands, receipts):
    rows = np.zeros(len(commands), schema.COMMAND_DTYPE)
    for key in ("arm_target", "hand_target", "request", "previous_arm_error_rad", "arm_error_rad"):
        rows[key].fill(np.nan)
    rows["sdk_codes"].fill(-1)
    rows["request_slot"] = rows["action_index"] = -1
    for row, entry in zip(rows, commands, strict=True):
        attempt = entry.attempt
        row["tick"], row["source"], row["kind"] = entry.tick, entry.source, entry.kind
        request = entry.request
        if request is not None:
            row["hand_mapping"] = request.mapping or ""
            row["request"][: len(request.values)] = request.values
            row["request_size"] = len(request.values)
            row["request_slot"], row["action_index"] = request.request_slot, request.action_index
        for key in ("stage", "attempt_ns", "submit_by_ns", "hand_confirmed_ns", "hand_request_id"):
            row[key] = getattr(attempt, key) or 0
        row["hand_feedback_ns"] = attempt.hand_feedback_timestamp_ns or 0
        if isinstance(attempt, CommandSubmission):
            for key, value in attempt.arm_tracking.items():
                row[key] = value
            row["command_id"] = attempt.command_id
            row["overcurrent"] = attempt.overcurrent
            row["arm_expires_ns"] = attempt.arm_expires_ns
            row["arm_published_ns"] = attempt.arm_published_ns or 0
            for key, value in receipts.get(attempt.command_id, {}).items():
                row[key] = value
            arm = attempt.command.arm_qpos
            if arm is not None and arm.shape == row["arm_target"].shape:
                row["arm_target"] = arm
            hand = attempt.command.hand_qpos
        else:
            hand = attempt.hand_target
        if hand is not None and hand.shape == row["hand_target"].shape:
            row["hand_target"] = hand
        for i, write in enumerate(attempt.hand_writes):
            row["sdk_started_ns"][i] = write.started_ns or 0
            row["sdk_reply_ns"][i] = write.reply_ns or 0
            if write.return_code is not None:
                row["sdk_codes"][i] = write.return_code
    return rows


class RawEpisodeWriter:
    def __init__(self, *, control_hz):
        self.control_hz = float(control_hz)
        self.files = ExitStack()
        self.num_ticks = 0
        self.first_rgb_ns = None
        self.last_color_number = None

    def open(self, path: Path, metadata, streams):
        parameters = json.dumps(metadata["effective_parameters"], allow_nan=False)
        self.path = path
        self.data = self.files.enter_context(h5py.File(path / "data.h5", "w"))
        self.data.create_group("meta").attrs.update(
            {**metadata, "effective_parameters": parameters},
            schema_version=SCHEMA_VERSION,
            termination_reason="recording_incomplete",
            control_hz=self.control_hz,
            **ACTION_SEMANTICS,
            joint_units="rad",
            **{f"{device}_joint_names": json.dumps(names) for device, names in schema.JOINT_NAMES.items()},
            hand_tactile_finger_order=schema.TACTILE_FINGER_ORDER,
            hand_tactile_scale_divisor=TACTILE_SCALE_DIVISOR,
        )
        group = self.data.create_group("streams")
        self.datasets = {}
        for name, stream in streams.items():
            dtype = stream.dtype
            if name == "camera":
                dtype = np.dtype([(k, dtype[k]) for k in dtype.names if k not in ("rgb", "depth")])
                self.open_camera(metadata, group)
            self.datasets[name] = group.create_dataset(name, (0,), maxshape=(None,), chunks=(32,), dtype=dtype)

    def open_camera(self, metadata, group):
        import av

        shape = metadata["camera_depth_height"], metadata["camera_depth_width"]
        self.depth = group.create_dataset(
            "depth",
            (0, *shape),
            maxshape=(None, *shape),
            dtype="u2",
            chunks=(1, *shape),
            shuffle=True,
            compression="gzip",
            compression_opts=1,
        )
        self.video = self.files.enter_context(av.open(str(self.path / "rgb.mp4"), "w", format="mp4"))
        fps = metadata["effective_parameters"]["camera_config"]["fps"]
        self.stream = cast(av.video.stream.VideoStream, self.video.add_stream("libx264rgb", rate=fps))
        self.stream.width, self.stream.height = metadata["camera_color_width"], metadata["camera_color_height"]
        self.stream.pix_fmt = "rgb24"
        self.stream.options = {"crf": "0", "preset": "ultrafast"}
        self.stream.codec_context.thread_count = 1
        self.stream.time_base = self.stream.codec_context.time_base = rgbd.RGB_TIME_BASE
        self.video.start_encoding()
        self.files.callback(self._encode, None)

    def _encode(self, frame):
        self.video.mux(self.stream.encode(frame))

    def append(self, name, rows):
        ds = self.datasets[name]
        start = len(ds)
        ds.resize(start + len(rows), axis=0)
        if name == "camera":
            import av

            self.depth.resize(start + len(rows), axis=0)
            self.depth[start:] = rows["depth"]
            for row in rows:
                if row["color_frame_number"] == self.last_color_number:
                    continue
                self.last_color_number = row["color_frame_number"]
                stamp = int(row["rgb_timestamp_ns"])
                if self.first_rgb_ns is None:
                    self.first_rgb_ns = stamp
                frame = av.VideoFrame.from_ndarray(row["rgb"], format="rgb24")
                frame.pts = rgbd.rgb_pts(stamp - self.first_rgb_ns)
                frame.time_base = rgbd.RGB_TIME_BASE
                self._encode(frame)
            rows = rows[list(ds.dtype.names)].astype(ds.dtype)
        ds[start:] = rows

    def finish(self, reason, ticks, commands, receipts, events, recording_truncated_reason=None):
        control = self.data.create_group("control")
        control["ticks"] = np.asarray(ticks, dtype=TICK_DTYPE)
        control["commands"] = command_rows(commands, receipts)
        control["events"] = np.asarray(events, dtype=schema.EVENT_DTYPE)
        self.num_ticks = len(ticks)
        attrs = self.data["meta"].attrs
        if recording_truncated_reason:
            attrs["recording_truncated_reason"] = recording_truncated_reason
        attrs["termination_reason"] = schema.termination_reason(reason, self.path)

    def close(self):
        self.files.close()
