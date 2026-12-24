import threading
import time
from collections import deque
from contextlib import contextmanager

import cv2
import numpy as np

from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot, DepthCalibration
from dexmani_real.utils import configure_logging, logger, reject_if, require

CHANNEL_NAMES = ("RGB", "depth")
# 来源停止产帧的设备超时；消费者另用 CameraConfig.max_frame_age_s。
SOURCE_STALL_TIMEOUT_NS = 2_000_000_000


def _intrinsics(stream, expected_shape) -> CameraIntrinsics:
    intr = stream.as_video_stream_profile().get_intrinsics()
    reject_if((intr.height, intr.width) != expected_shape, "mismatched RealSense resolution")
    return CameraIntrinsics(
        intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy, str(intr.model), tuple(intr.coeffs)
    )


class RealSenseCamera:
    def __init__(self, config, *, depth_enabled: bool = True, prioritize_fps: bool = True):
        self.config, self.depth_enabled, self.prioritize_fps = config, depth_enabled, prioritize_fps
        self.depth_calibration: DepthCalibration | None = None
        self.active_serial: str
        self.pipeline = None
        self.condition = threading.Condition()
        self.pending: deque = deque(maxlen=3)

    @contextmanager
    def stream(self):
        """启动、预热和消费期间由同一作用域持有 SDK 上下文，退出时停止回调。"""
        import pyrealsense2 as rs

        reject_if(self.pipeline is not None, "RealSense is already connected", RuntimeError)
        context = rs.context()
        config = self._stream_config(rs, context)
        # 发现 context 与 pipeline 一起存活，避免 L515 RGB-only 的帧号被重置。
        self.callback_error: Exception | None = None
        self.last_identity: tuple[int, ...] = ()
        self.received_ns = [time.monotonic_ns()] * (2 if self.depth_enabled else 1)
        pipeline = self.pipeline = rs.pipeline(context)
        completed = False
        try:
            profile = pipeline.start(config, self.receive_frame)
            device = profile.get_device()
            if self.depth_enabled:
                self._configure_depth(rs, profile, device)
            if self.prioritize_fps:
                color, option = device.first_color_sensor(), rs.option.auto_exposure_priority
                if color.supports(option):
                    color.set_option(option, 0.0)
            self.color_intrinsics = _intrinsics(profile.get_stream(rs.stream.color), self.config.image_shape)
            for _ in range(self.config.warmup_frames):
                self.wait_for_frame()
            yield self
            completed = True
        finally:
            # stop 等待在途回调退出，不能持有回调也要取得的 condition。
            try:
                pipeline.stop()
            except Exception:
                if completed:
                    raise
                logger.exception("RealSense shutdown also failed")
            else:
                self.pipeline = None
                self.pending.clear()

    def _stream_config(self, rs, context):
        serials = [d.get_info(rs.camera_info.serial_number) for d in context.query_devices()]
        serial = self.config.serial
        if serial is None:
            require(len(serials) == 1, "configure a RealSense serial", RuntimeError)
            serial = serials[0]
        require(isinstance(serial, str) and serial.strip() and serial in serials, f"missing RealSense {serial}")
        self.active_serial = serial
        config = rs.config()
        config.enable_device(self.active_serial)
        streams = [(rs.stream.color, rs.format.bgr8)]
        if self.depth_enabled:
            streams.append((rs.stream.depth, rs.format.z16))
        for stream, pixel_format in streams:
            config.enable_stream(stream, self.config.width, self.config.height, pixel_format, self.config.fps)
        return config

    def snapshot(self, base_from_color: np.ndarray | None = None) -> CameraSnapshot:
        return CameraSnapshot(self.active_serial, self.color_intrinsics, self.depth_calibration, base_from_color)

    def _configure_depth(self, rs, profile, device):
        depth_sensor = device.first_depth_sensor()
        if device.get_info(rs.camera_info.product_line) == "L500":
            preset, confidence = self.config.l515_visual_preset, self.config.l515_confidence_threshold
            depth_sensor.set_option(rs.option.visual_preset, preset)
            time.sleep(0.5)
            if confidence is not None:
                depth_sensor.set_option(rs.option.confidence_threshold, confidence)
        else:
            for option, value in ((rs.option.emitter_enabled, 1.0), (rs.option.visual_preset, 3.0)):
                if depth_sensor.supports(option):
                    depth_sensor.set_option(option, value)
        stream = profile.get_stream(rs.stream.depth)
        intr = _intrinsics(stream, self.config.image_shape)
        extr = stream.get_extrinsics_to(profile.get_stream(rs.stream.color))
        transform = np.eye(4)
        # librealsense 按列存储旋转矩阵，平移单位为米。
        transform[:3, :3] = np.asarray(extr.rotation).reshape(3, 3, order="F")
        transform[:3, 3] = extr.translation
        self.depth_calibration = DepthCalibration(intr, float(depth_sensor.get_depth_scale()), transform)

    def receive_frame(self, queued):
        """SDK 回调入口；按到达顺序保留最近三组，满时自动淘汰最旧的未读帧。"""
        try:
            received, frames = time.monotonic_ns(), queued.as_frameset()
            channels = [frames.get_color_frame()]
            if self.depth_enabled:
                channels.append(frames.get_depth_frame())
            for i, frame in enumerate(channels):
                require(frame, f"missing RealSense {CHANNEL_NAMES[i]}", RuntimeError)
            identity = tuple(frame.get_frame_number() for frame in channels)
            with self.condition:
                if self.callback_error is not None or identity == self.last_identity:
                    return
                for i, number in enumerate(identity):
                    previous = self.last_identity[i] if self.last_identity else -1
                    reject_if(number < 0 or number < previous, "RealSense frame counter decreased", RuntimeError)
                    if number != previous:
                        self.received_ns[i] = received
                frames.keep()
                self.last_identity = identity
                self.pending.append((frames, identity, tuple(self.received_ns)))
                self.condition.notify()
        except Exception as error:  # noqa: BLE001 — SDK 回调须唤醒读端，由 read() 传播首个异常。
            with self.condition:
                if self.callback_error is None:
                    self.callback_error = error
                    self.pending.clear()
                    self.condition.notify()

    def read(self, *, timeout_s: float = 0.3) -> dict | None:
        with self.condition:
            self.condition.wait_for(lambda: self.pending or self.callback_error, timeout=timeout_s)
            if self.callback_error is not None:
                raise self.callback_error
            oldest = min(self.received_ns)
            if time.monotonic_ns() - oldest >= SOURCE_STALL_TIMEOUT_NS:
                name = CHANNEL_NAMES[self.received_ns.index(oldest)]
                raise TimeoutError(f"RealSense stopped producing new {name}")
            if not self.pending:
                return None
            frames, identity, stamps = self.pending.popleft()

        bgr = np.asarray(frames.get_color_frame().get_data())
        shape = self.config.image_shape
        reject_if(bgr.dtype != np.uint8 or bgr.shape != (*shape, 3), "expected uint8 color [H,W,3]")
        # 帧组与共享缓冲共用字段。重复图像沿用首次接收时间，组合时钟取较早一路。
        sample: dict = {"rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "timestamp_ns": min(stamps)}
        sample.update(color_frame_number=identity[0], rgb_timestamp_ns=stamps[0])
        if self.depth_enabled:
            depth = np.asarray(frames.get_depth_frame().get_data())
            reject_if(depth.dtype != np.uint16 or depth.shape != shape, "expected uint16 depth [H,W]")
            # SDK 会复用深度缓冲；彩色图已由 cvtColor 生成独立副本。
            sample.update(depth=depth.copy(), depth_frame_number=identity[1], depth_timestamp_ns=stamps[1])
        return sample

    def wait_for_frame(self) -> dict:
        while (frame := self.read()) is None:
            pass
        return frame


def run_camera(shared, config, metadata):
    configure_logging()
    # 独立相机进程只做通道交换，无需唤醒 OpenCV 线程池。
    cv2.setNumThreads(1)
    frames = shared.camera
    camera = RealSenseCamera(config, depth_enabled="depth" in frames.field_names)
    with camera.stream():
        with metadata:
            metadata.send(camera.snapshot())
        while shared.is_running.value:
            frame = camera.read()
            if frame is not None:
                frames.write(**frame)
