"""RealSense 原生 RGB-D 采集。每个图像通道保留首次接收时间。"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from dexmani_real.configs.sensor import CameraConfig
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot, DepthCalibration
from dexmani_real.utils.log import configure_logging

if TYPE_CHECKING:
    import pyrealsense2 as rs

logger = logging.getLogger(__name__)
WARMUP_FRAMES = 10
# 来源停止产帧的设备超时；消费者另用 CameraConfig.max_frame_age_s。
SOURCE_STALL_TIMEOUT_NS = 2_000_000_000


@dataclass(frozen=True)
class CameraFrame:
    """各通道首次接收时间。只有使用 RGB-D 组合时才取较早者。"""

    rgb: np.ndarray
    depth: np.ndarray | None
    depth_frame_number: int | None
    color_frame_number: int
    rgb_timestamp_ns: int
    depth_timestamp_ns: int | None
    color_drops: int
    depth_drops: int
    queue_drops: int

    @property
    def timestamp_ns(self) -> int:
        return (
            self.rgb_timestamp_ns
            if self.depth_timestamp_ns is None
            else min(self.rgb_timestamp_ns, self.depth_timestamp_ns)
        )


def _intrinsics(stream) -> CameraIntrinsics:
    intr = stream.as_video_stream_profile().get_intrinsics()
    return CameraIntrinsics(
        intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy, str(intr.model), tuple(intr.coeffs)
    )


class RealSenseCamera:
    def __init__(self, config: CameraConfig, *, depth_enabled: bool = True, prioritize_fps: bool = True):
        self.config = config
        self.depth_enabled = depth_enabled
        self.prioritize_fps = prioritize_fps
        self.depth_calibration: DepthCalibration | None = None
        self.active_serial: str
        self.pipeline: rs.pipeline | None = None
        self.condition = threading.Condition()
        self.pending: deque = deque(maxlen=3)
        self.queue_drops = 0
        self.drops = [0, 0]
        self.callback_error: Exception | None = None
        self.last_identity: tuple[int, ...] = ()
        self.received_ns = [0, 0] if depth_enabled else [0]

    @contextmanager
    def stream(self):
        """启动、预热和消费期间由同一作用域持有 SDK 上下文，退出时停止回调。"""
        import pyrealsense2 as rs

        if self.pipeline is not None:
            raise RuntimeError("RealSense is already connected")
        context = rs.context()
        config = self._stream_config(context)
        # 发现 context 与 pipeline 一起存活，避免 L515 RGB-only 的帧号被重置。
        self.pending.clear()
        self.queue_drops = 0
        self.drops = [0, 0]
        self.callback_error = None
        self.last_identity = ()
        self.received_ns = [time.monotonic_ns()] * len(self.received_ns)
        self.pipeline = rs.pipeline(context)
        completed = False
        try:
            profile = self.pipeline.start(config, self.receive_frame)
            device = profile.get_device()
            if self.depth_enabled:
                self._configure_depth(profile, device)
            self._configure_color(profile, device)
            for _ in range(WARMUP_FRAMES):
                self.read()
            yield self
            completed = True
        finally:
            # stop 等待在途回调退出，不能持有回调也要取得的 condition。
            try:
                self.pipeline.stop()
            except Exception:
                if completed:
                    raise
                logger.exception("RealSense shutdown also failed")
            else:
                self.pipeline = None
                self.pending.clear()

    def _stream_config(self, context):
        import pyrealsense2 as rs

        devices = list(context.query_devices())
        if self.config.serial is None:
            if len(devices) != 1:
                raise RuntimeError("Expected one RealSense camera; configure a serial otherwise")
            self.active_serial = devices[0].get_info(rs.camera_info.serial_number)
            if not isinstance(self.active_serial, str) or not self.active_serial.strip():
                raise ValueError("active camera serial must be nonempty")
        else:
            self.active_serial = self.config.serial
            if not any(d.get_info(rs.camera_info.serial_number) == self.active_serial for d in devices):
                raise RuntimeError(f"No RealSense camera with serial={self.active_serial}")

        config = rs.config()
        config.enable_device(self.active_serial)
        streams = [(rs.stream.color, rs.format.bgr8)]
        if self.depth_enabled:
            streams.append((rs.stream.depth, rs.format.z16))
        for stream, pixel_format in streams:
            config.enable_stream(stream, self.config.width, self.config.height, pixel_format, self.config.fps)
        return config

    def _configure_color(self, profile, device):
        import pyrealsense2 as rs

        if self.prioritize_fps:
            color_sensor = device.first_color_sensor()
            option = rs.option.auto_exposure_priority
            if color_sensor.supports(option):
                color_sensor.set_option(option, 0.0)

        self.color_intrinsics = _intrinsics(profile.get_stream(rs.stream.color))
        if (self.color_intrinsics.height, self.color_intrinsics.width) != self.config.image_shape:
            raise ValueError("RealSense color profile differs from the configured image shape")

    def snapshot(self, base_from_color: np.ndarray | None = None) -> CameraSnapshot:
        return CameraSnapshot(self.active_serial, self.color_intrinsics, self.depth_calibration, base_from_color)

    def _configure_depth(self, profile, device):
        import pyrealsense2 as rs

        depth_sensor = device.first_depth_sensor()
        if device.get_info(rs.camera_info.product_line) == "L500":
            preset, confidence = self.config.l515_visual_preset, self.config.l515_confidence_threshold
            if type(preset) is not int or not 0 <= preset <= 5:
                raise ValueError("camera l515_visual_preset must be an integer in [0, 5]")
            if confidence is not None and (type(confidence) is not int or not 0 <= confidence <= 3):
                raise ValueError("camera l515_confidence_threshold must be in [0, 3] or null")
            depth_sensor.set_option(rs.option.visual_preset, preset)
            time.sleep(0.5)
            if confidence is not None:
                depth_sensor.set_option(rs.option.confidence_threshold, confidence)
        else:
            for option, value in ((rs.option.emitter_enabled, 1.0), (rs.option.visual_preset, 3.0)):
                if depth_sensor.supports(option):
                    depth_sensor.set_option(option, value)
        stream = profile.get_stream(rs.stream.depth)
        intr = _intrinsics(stream)
        if (intr.height, intr.width) != self.config.image_shape:
            raise ValueError("RealSense depth profile differs from the configured image shape")
        extr = stream.get_extrinsics_to(profile.get_stream(rs.stream.color))
        transform = np.eye(4)
        # librealsense 按列存储旋转矩阵，平移单位为米。
        transform[:3, :3] = np.asarray(extr.rotation).reshape(3, 3, order="F")
        transform[:3, 3] = extr.translation
        self.depth_calibration = DepthCalibration(intr, float(depth_sensor.get_depth_scale()), transform)

    def receive_frame(self, queued):
        """SDK 回调入口；按到达顺序保留最近三组，满时自动淘汰最旧的未读帧。"""
        try:
            received = time.monotonic_ns()
            frames = queued.as_frameset()
            channels = [frames.get_color_frame()]
            if self.depth_enabled:
                channels.append(frames.get_depth_frame())
            for name, frame in zip(("RGB", "depth"), channels):
                if not frame:
                    raise RuntimeError(f"RealSense frameset is missing {name}")
            identity = tuple(frame.get_frame_number() for frame in channels)
            with self.condition:
                if self.callback_error is not None or identity == self.last_identity:
                    return
                for i, number in enumerate(identity):
                    previous = self.last_identity[i] if self.last_identity else -1
                    if number < 0 or number < previous:
                        name = "RGB" if i == 0 else "depth"
                        raise RuntimeError(f"RealSense {name} frame identity is invalid or moved backward")
                    if number != previous:
                        if previous >= 0:
                            self.drops[i] += number - previous - 1
                        self.received_ns[i] = received
                frames.keep()
                self.last_identity = identity
                if len(self.pending) == self.pending.maxlen:
                    self.queue_drops += 1
                self.pending.append((frames, identity, tuple(self.received_ns), tuple(self.drops), self.queue_drops))
                self.condition.notify()
        except Exception as error:  # noqa: BLE001 — SDK 回调须唤醒读端，由 read() 传播首个异常。
            with self.condition:
                if self.callback_error is None:
                    self.callback_error = error
                    self.pending.clear()
                    self.condition.notify()

    def read(self, *, timeout_s: float = 0.3) -> CameraFrame | None:
        with self.condition:
            self.condition.wait_for(lambda: self.pending or self.callback_error, timeout=timeout_s)
            if self.callback_error is not None:
                raise self.callback_error
            if time.monotonic_ns() - min(self.received_ns) >= SOURCE_STALL_TIMEOUT_NS:
                name = "RGB" if min(self.received_ns) == self.received_ns[0] else "depth"
                raise TimeoutError(f"RealSense stopped producing new {name}")
            if not self.pending:
                return None
            frames, identity, stamps, drops, queue_drops = self.pending.popleft()

        bgr = np.asarray(frames.get_color_frame().get_data())
        shape = self.config.image_shape
        if bgr.dtype != np.uint8 or bgr.shape != (*shape, 3):
            raise ValueError("camera color must be uint8 [H,W,3] matching color intrinsics")
        depth = None
        if self.depth_enabled:
            depth = np.asarray(frames.get_depth_frame().get_data())
            if depth.dtype != np.uint16 or depth.shape != shape:
                raise ValueError("native camera depth must be uint16 [H,W] matching depth intrinsics")
            depth = depth.copy()
        # SDK 缓冲在返回后可能复用；只复制实际采集的图像。
        return CameraFrame(
            rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            depth=depth,
            color_frame_number=identity[0],
            depth_frame_number=identity[1] if self.depth_enabled else None,
            rgb_timestamp_ns=stamps[0],
            depth_timestamp_ns=stamps[1] if self.depth_enabled else None,
            color_drops=drops[0],
            depth_drops=drops[1],
            queue_drops=queue_drops,
        )

    def wait_for_frame(self) -> CameraFrame:
        """交互采样等待下一帧。底层读取负责检测停流并传播回调错误。"""
        while (frame := self.read()) is None:
            pass
        return frame


def run_camera(shared, config: CameraConfig, metadata):
    configure_logging()
    # 独立相机进程只做通道交换，无需唤醒 OpenCV 线程池。
    cv2.setNumThreads(1)
    camera = RealSenseCamera(config, depth_enabled="depth" in shared.camera.field_names)
    with camera.stream():
        with metadata:
            metadata.send(camera.snapshot())
        while shared.is_running.value:
            frame = camera.read()
            if frame is None:
                continue
            depth = (
                {}
                if frame.depth is None
                else {
                    "depth": frame.depth,
                    "depth_timestamp_ns": frame.depth_timestamp_ns,
                    "depth_frame_number": frame.depth_frame_number,
                }
            )
            shared.camera.write(
                timestamp_ns=frame.timestamp_ns,
                rgb_timestamp_ns=frame.rgb_timestamp_ns,
                rgb=frame.rgb,
                color_frame_number=frame.color_frame_number,
                color_drops=frame.color_drops,
                depth_drops=frame.depth_drops,
                queue_drops=frame.queue_drops,
                **depth,
            )
