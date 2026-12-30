import time
from dataclasses import dataclass
from typing import Literal
import numpy as np
from dexmani_real.configs.real import HOI_POINT_SHAPE, CameraConfig
from dexmani_real.observations.alignment import HISTORY_SAMPLES
from dexmani_real.utils import fields
from dexmani_real.utils.processes import SPAWN
from dexmani_real.utils.shared_memory import SharedMemoryRingBuffer

# 组合观测的 recv_ts_ns 取腕部与关键点中较早的接收时刻。
VR_DTYPE = np.dtype([
    ("wrist_pos", "f8", 3),
    ("wrist_quat_wxyz", "f8", 4),
    ("landmarks", "f8", (21, 3)),
    *fields("recv_ts_ns wrist_recv_ts_ns landmarks_recv_ts_ns wrist_sequence_id landmarks_sequence_id", "u8"),
])

# 点云单独发布，仍按原相机帧的序号和时间对齐。
CLOUD_DTYPE = np.dtype([
    ("request_sequence", "u8"),
    ("object_pointcloud", "f4", HOI_POINT_SHAPE),
    *fields("sequence_id timestamp_ns", "i8"),
])

CAMERA_TIMESTAMPS = ("timestamp_ns", "rgb_timestamp_ns", "depth_timestamp_ns")
RGBD_FRAME_FIELDS = np.dtype(
    [(key, "<u8") for key in CAMERA_TIMESTAMPS]
    + fields("color_frame_number depth_frame_number", "<i8")
)

@dataclass(frozen=True, slots=True)
class CameraRequest:
    output: Literal["snapshot", "clock", "images"]
    depth: bool

    def buffer(self, config: CameraConfig) -> SharedMemoryRingBuffer | None:
        if self.output == "snapshot":
            return None
        clocks = CAMERA_TIMESTAMPS if self.depth else CAMERA_TIMESTAMPS[:2]
        layout: list[tuple] = [(key, RGBD_FRAME_FIELDS[key]) for key in (*clocks, "color_frame_number")]
        if self.output == "images":
            layout.append(("rgb", "u1", (*config.image_shape, 3)))
        if self.depth:
            layout.append(("depth_frame_number", RGBD_FRAME_FIELDS["depth_frame_number"]))
            if self.output == "images":
                layout.append(("depth", "<u2", config.image_shape))
        return SharedMemoryRingBuffer(np.dtype(layout), max(HISTORY_SAMPLES + 2, 2 * config.fps + 4))

class SensorChannels:
    def __init__(self, *, camera: SharedMemoryRingBuffer | None, vr: bool, hoi: bool):
        self.camera = camera

        self.vr = SharedMemoryRingBuffer(VR_DTYPE, capacity=320) if vr else None
        self.is_running = SPAWN.RawValue("b", True)

        self.hoi_request = self.cloud = None
        if hoi:
            request = [("active", "?"), ("after_ns", "u8"), ("after_sequence", "u8")]
            self.hoi_request = SharedMemoryRingBuffer(request)
            self.hoi_ready = SPAWN.RawValue("b", False)
            self.cloud = SharedMemoryRingBuffer(CLOUD_DTYPE)

    def request_hoi(self, *, active: bool) -> None:
        assert self.hoi_request is not None and self.camera is not None
        self.hoi_request.write(
            active=active,
            after_ns=time.monotonic_ns(),
            after_sequence=self.camera.latest_sequence,
        )

    def read_cloud(self, sequence=None, *, payload=False):
        assert self.cloud is not None and self.hoi_request is not None
        sequence = self.cloud.latest_sequence if sequence is None else sequence
        if not sequence:
            return None
        columns = None if payload else ("request_sequence", "timestamp_ns", "sequence_id")
        cloud = self.cloud.read_sequence(sequence, fields=columns)
        return cloud if cloud["request_sequence"] == self.hoi_request.latest_sequence else None

def sample_streams(robot, channels):
    streams = {name: device.io.feedback for name in ("arm", "hand") if (device := getattr(robot, name))}
    if channels:
        streams.update({
            name: stream
            for name in ("camera", "vr", "cloud")
            if (stream := getattr(channels, name)) is not None
        })
    return streams
