"""观测通道及其共享帧。字段、序号和来源时间也用于 Raw 持久化。"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.configs.perception.pointcloud import HOI_POINT_SHAPE
from dexmani_real.observations.alignment import HISTORY_SAMPLES
from dexmani_real.utils.shared_memory import SPAWN, SharedMemoryRingBuffer

if TYPE_CHECKING:
    from dexmani_real.configs.devices.sensors import CameraConfig

# 组合观测的 recv_ts_ns 取腕部与关键点中较早的接收时刻。
VR_DTYPE = np.dtype(
    [
        ("wrist_pos", "<f8", (3,)),
        ("wrist_quat_wxyz", "<f8", (4,)),
        ("landmarks", "<f8", (21, 3)),
        ("recv_ts_ns", "<u8"),
        ("wrist_recv_ts_ns", "<u8"),
        ("landmarks_recv_ts_ns", "<u8"),
        ("wrist_sequence_id", "<u8"),
        ("landmarks_sequence_id", "<u8"),
        ("connection_epoch", "<u8"),
    ],
    align=True,
)

CLOUD_DTYPE = np.dtype(
    [
        ("request_sequence", "u8"),
        ("object_pointcloud", "f4", HOI_POINT_SHAPE),
        ("sequence_id", "i8"),
        ("timestamp_ns", "i8"),
    ]
)


# Raw 保存与在线快照相同的帧组时钟和计数器。RGB 与深度载荷另存。
CAMERA_TIMESTAMPS = ("timestamp_ns", "rgb_timestamp_ns", "depth_timestamp_ns")
CAMERA_COUNTERS = ("color_frame_number", "color_drops", "depth_drops", "queue_drops")
RGBD_FRAME_FIELDS = np.dtype(
    [(key, "<u8") for key in CAMERA_TIMESTAMPS] + [(key, "<i8") for key in (*CAMERA_COUNTERS, "depth_frame_number")]
)


class SensorChannels:
    """共享样本和请求代次，只有各传感器的采集进程会发布对应的样本。"""

    def __init__(self, *, camera: CameraConfig | None, vr: bool, depth_enabled: bool = True, hoi: bool = False):
        if hoi and (camera is None or not depth_enabled):
            raise ValueError("object tracking requires an RGB-D camera channel")
        self.camera = None
        self.camera_clocks = CAMERA_TIMESTAMPS if depth_enabled else CAMERA_TIMESTAMPS[:2]
        if camera is not None:
            shape = camera.image_shape
            fields: list[tuple] = [(k, RGBD_FRAME_FIELDS[k]) for k in (*self.camera_clocks, *CAMERA_COUNTERS)]
            fields.append(("rgb", "u1", (*shape, 3)))
            if depth_enabled:
                fields.append(("depth_frame_number", RGBD_FRAME_FIELDS["depth_frame_number"]))
                fields.append(("depth", "<u2", shape))
            self.camera = SharedMemoryRingBuffer(
                np.dtype(fields), capacity=max(HISTORY_SAMPLES + 2, 2 * camera.fps + 4)
            )

        self.vr = SharedMemoryRingBuffer(VR_DTYPE, capacity=320) if vr else None
        # VR worker 是唯一写者，断开即推进，下一份数据可能尚未发布。
        self.vr_connection_epoch = SPAWN.RawValue("Q", 0) if vr else None
        self.is_running = SPAWN.RawValue("b", True)

        # 点云的 sequence_id 和时钟始终来自原相机帧，独立于点云自身的发布序号。
        self.cloud = self.hoi_request = self.hoi_ready = None
        if hoi:
            self.hoi_request = SharedMemoryRingBuffer([("active", "?"), ("after_ns", "u8"), ("after_sequence", "u8")])
            self.hoi_ready = SPAWN.RawValue("b", False)
            self.cloud = SharedMemoryRingBuffer(CLOUD_DTYPE)

    def request_hoi(self, *, active: bool) -> None:
        """每次启停都发布新序号，旧跟踪任务即使晚到也无法进入新一轮。"""
        assert self.hoi_request is not None and self.camera is not None
        self.hoi_request.write(active=active, after_ns=time.monotonic_ns(), after_sequence=self.camera.latest_sequence)

    def camera_timing(self, tick=None):
        if self.camera is None:
            return None
        sequence = self.camera.latest_sequence if tick is None else int(tick["camera_sequence"])
        return self.camera.read_sequence(sequence, fields=self.camera_clocks) if sequence else None

    def publish_cloud(self, source: tuple[dict, int], **fields) -> None:
        """序号、时钟和配图必须来自计算点云的同一个快照。"""
        frame, sequence = source
        assert self.cloud is not None
        self.cloud.write(sequence_id=sequence, timestamp_ns=frame["timestamp_ns"], **fields)

    def read_cloud(self, sequence=None, *, payload=False):
        """已发布的最近有效跟踪结果只在当前请求内可见。"""
        assert self.cloud is not None and self.hoi_request is not None
        if sequence is None:
            sequence = self.cloud.latest_sequence
        if not sequence:
            return None
        fields = None if payload else ("request_sequence", "timestamp_ns", "sequence_id")
        data = self.cloud.read_sequence(sequence, fields=fields)
        return data if data["request_sequence"] == self.hoi_request.latest_sequence else None


def sample_streams(robot, channels):
    streams = robot.feedback_streams()
    if channels:
        for name in ("camera", "vr", "cloud"):
            stream = getattr(channels, name)
            if stream is not None:
                streams[name] = stream
    return streams
