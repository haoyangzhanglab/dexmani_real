import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import overload
import numpy as np
from dexmani_real.configs.real import CameraConfig
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot, DepthCalibration
from dexmani_real.utils import logger, reject_if, require

CHANNEL_NAMES = ("RGB", "depth")
SOURCE_STALL_TIMEOUT_NS = 2_000_000_000

def _stream_config(rs, context, config: CameraConfig, depth: bool):
    serials = [device.get_info(rs.camera_info.serial_number) for device in context.query_devices()]
    require(serials, "no RealSense connected", RuntimeError)
    require(config.serial is not None or len(serials) == 1, "configure a RealSense serial", RuntimeError)
    serial = config.serial if config.serial is not None else serials[0]
    require(serial and serial in serials, f"missing RealSense {serial}", RuntimeError)

    streams = rs.config()
    streams.enable_device(serial)
    streams.enable_stream(rs.stream.color, config.width, config.height, rs.format.rgb8, config.fps)
    if depth:
        streams.enable_stream(rs.stream.depth, config.width, config.height, rs.format.z16, config.fps)
    return streams

def _intrinsics(stream, config: CameraConfig) -> CameraIntrinsics:
    intr = stream.as_video_stream_profile().get_intrinsics()
    reject_if((intr.height, intr.width) != config.image_shape, "mismatched RealSense resolution")
    return CameraIntrinsics(
        intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy,
        str(intr.model), tuple(intr.coeffs),
    )

def _configure_depth(rs, profile, config: CameraConfig) -> DepthCalibration:
    device = profile.get_device()
    sensor = device.first_depth_sensor()
    if device.get_info(rs.camera_info.product_line) == "L500":
        sensor.set_option(rs.option.visual_preset, config.l515_visual_preset)
        time.sleep(0.5)
        if config.l515_confidence_threshold is not None:
            sensor.set_option(rs.option.confidence_threshold, config.l515_confidence_threshold)
    else:
        for option, value in ((rs.option.emitter_enabled, 1.0), (rs.option.visual_preset, 3.0)):
            if sensor.supports(option):
                sensor.set_option(option, value)

    stream = profile.get_stream(rs.stream.depth)
    extrinsics = stream.get_extrinsics_to(profile.get_stream(rs.stream.color))
    # librealsense 按列存储旋转矩阵，平移单位为米。
    color_from_depth = np.eye(4)
    color_from_depth[:3, :3] = np.asarray(extrinsics.rotation).reshape(3, 3, order="F")
    color_from_depth[:3, 3] = extrinsics.translation
    return DepthCalibration(_intrinsics(stream, config), float(sensor.get_depth_scale()), color_from_depth)

def _snapshot(rs, profile, config: CameraConfig, depth: DepthCalibration | None) -> CameraSnapshot:
    serial = profile.get_device().get_info(rs.camera_info.serial_number)
    color = _intrinsics(profile.get_stream(rs.stream.color), config)
    return CameraSnapshot(serial, color, depth, None)

def resolve_realsense(config: CameraConfig) -> CameraSnapshot:
    """只查询固定参数，不开流或修改设备选项。"""
    import pyrealsense2 as rs

    context = rs.context()
    streams = _stream_config(rs, context, config, depth=False)
    profile = streams.resolve(rs.pipeline(context))
    return _snapshot(rs, profile, config, None)

@dataclass(frozen=True, slots=True)
class CameraFrame:
    """像素是 SDK 缓冲区的只读视图。使用期间持有此帧，修改或留存前先复制。"""

    timing: dict[str, int]
    _channels: tuple
    _shape: tuple[int, int]

    @property
    def rgb(self) -> np.ndarray:
        rgb = np.asarray(self._channels[0].get_data())
        reject_if(rgb.dtype != np.uint8 or rgb.shape != (*self._shape, 3), "expected uint8 RGB [H,W,3]")
        rgb.setflags(write=False)
        return rgb

    @property
    def depth(self) -> np.ndarray:
        require(len(self._channels) == 2, "RealSense depth stream is disabled", RuntimeError)
        depth = np.asarray(self._channels[1].get_data())
        reject_if(depth.dtype != np.uint16 or depth.shape != self._shape, "expected uint16 depth [H,W]")
        depth.setflags(write=False)
        return depth

class RealSenseStream:
    snapshot: CameraSnapshot

    def __init__(self, shape: tuple[int, int], depth: bool):
        self._shape = shape
        self._depth = depth
        self._condition = threading.Condition()
        self._pending: deque[CameraFrame] = deque(maxlen=3)
        self._error: Exception | None = None
        self._ids = (-1,) * (2 if depth else 1)
        self._received_ns: tuple[int, ...] = ()
        self._first_deadline_ns: int | None = None

    def _receive(self, queued) -> None:
        try:
            now_ns = time.monotonic_ns()
            frames = queued.as_frameset()
            color = frames.get_color_frame()
            channels = (color, frames.get_depth_frame()) if self._depth else (color,)
            require(all(channels), "missing RealSense channel", RuntimeError)
            ids = tuple(frame.get_frame_number() for frame in channels)

            with self._condition:
                if self._error is not None:
                    return

                for current, previous in zip(ids, self._ids, strict=True):
                    require(current >= max(0, previous), "RealSense counter decreased", RuntimeError)
                if ids == self._ids:
                    return
                # 一路更新时，另一路沿用首次接收时间，即使它所在的旧帧组已被淘汰。
                stamps = tuple(
                    now_ns if number != self._ids[i] else self._received_ns[i]
                    for i, number in enumerate(ids)
                )
                timing = {"timestamp_ns": min(stamps), "color_frame_number": ids[0], "rgb_timestamp_ns": stamps[0]}
                if self._depth:
                    timing.update(depth_frame_number=ids[1], depth_timestamp_ns=stamps[1])

                frames.keep()
                self._ids, self._received_ns = ids, stamps
                self._pending.append(CameraFrame(timing, channels, self._shape))
                self._condition.notify()
        except Exception as error:  # noqa: BLE001 — SDK 回调中保留首个异常，唤醒读端传播。
            with self._condition:
                if self._error is None:
                    self._error = error
                    self._pending.clear()
                    self._condition.notify()

    @overload
    def read(self, *, timeout_s: None = None, latest: bool = False) -> CameraFrame: ...

    @overload
    def read(self, *, timeout_s: float, latest: bool = False) -> CameraFrame | None: ...

    def read(self, *, timeout_s: float | None = None, latest: bool = False) -> CameraFrame | None:
        """默认按序等待。限时未到帧返回 None，任一通道停更两秒则报错。"""
        deadline_ns = None if timeout_s is None else time.monotonic_ns() + int(timeout_s * 1e9)
        with self._condition:
            while True:
                if self._error is not None:
                    raise self._error

                now_ns = time.monotonic_ns()
                if self._received_ns:
                    oldest_ns = min(self._received_ns)
                    stall_ns = oldest_ns + SOURCE_STALL_TIMEOUT_NS
                    if now_ns >= stall_ns:
                        channel = CHANNEL_NAMES[self._received_ns.index(oldest_ns)]
                        raise TimeoutError(f"RealSense stopped producing new {channel}")
                else:
                    # 从首次读帧开始计时，排除 SDK 启动耗时。短轮询共用同一截止时间。
                    if self._first_deadline_ns is None:
                        self._first_deadline_ns = now_ns + SOURCE_STALL_TIMEOUT_NS
                    stall_ns = self._first_deadline_ns
                    if now_ns >= stall_ns:
                        raise TimeoutError("Timed out waiting for the first RealSense frame")

                if self._pending:
                    if not latest:
                        return self._pending.popleft()
                    frame = self._pending.pop()
                    self._pending.clear()
                    return frame

                if deadline_ns is not None and now_ns >= deadline_ns:
                    return None
                wake_ns = stall_ns if deadline_ns is None else min(stall_ns, deadline_ns)
                self._condition.wait((wake_ns - now_ns) / 1e9)

@contextmanager
def open_realsense(config: CameraConfig, *, depth: bool, prioritize_fps: bool = True) -> Iterator[RealSenseStream]:
    """打开一台相机，预热后提供 RGB 和可选的原生 Z16 深度。"""
    import pyrealsense2 as rs

    # 设备发现与采集共用 SDK 上下文，避免 L515 仅采彩色时重置帧号。
    context = rs.context()
    streams = _stream_config(rs, context, config, depth)
    pipeline = rs.pipeline(context)
    camera = RealSenseStream(config.image_shape, depth)
    completed = False
    try:
        profile = pipeline.start(streams, camera._receive)
        calibration = _configure_depth(rs, profile, config) if depth else None
        if prioritize_fps:
            color = profile.get_device().first_color_sensor()
            option = rs.option.auto_exposure_priority
            if color.supports(option):
                color.set_option(option, 0.0)
        camera.snapshot = _snapshot(rs, profile, config, calibration)
        for _ in range(config.warmup_frames):
            camera.read()

        yield camera
        completed = True
    finally:
        # stop 会等待在途回调，不能持有回调需要的锁。
        try:
            pipeline.stop()
        except Exception:
            if completed:
                raise
            logger.exception("RealSense shutdown also failed")
        finally:
            camera._pending.clear()
