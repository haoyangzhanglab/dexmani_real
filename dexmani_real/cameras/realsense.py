import threading
import time
from collections import deque
from contextlib import contextmanager
import cv2
import numpy as np
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot, DepthCalibration
from dexmani_real.utils import configure_logging, logger, reject_if, require

CHANNEL_NAMES = ("RGB", "depth")
SOURCE_STALL_TIMEOUT_NS = 2_000_000_000  # 设备停帧超时，观测时效另用 CameraConfig.max_frame_age_s。

def _intrinsics(stream, expected_shape) -> CameraIntrinsics:
    intr = stream.as_video_stream_profile().get_intrinsics()
    reject_if((intr.height, intr.width) != expected_shape, "mismatched RealSense resolution")
    return CameraIntrinsics(
        intr.width, intr.height,
        intr.fx, intr.fy, intr.ppx, intr.ppy,
        str(intr.model), tuple(intr.coeffs),
    )

class RealSenseCamera:
    def __init__(self, config, *, depth_enabled: bool = True, prioritize_fps: bool = True):
        self.config, self.depth_enabled, self.prioritize_fps = config, depth_enabled, prioritize_fps
        self.depth_calibration: DepthCalibration | None = None
        self.pipeline, self.condition = None, threading.Condition()
        self.pending: deque = deque(maxlen=3)

    @contextmanager
    def stream(self):
        import pyrealsense2 as rs

        reject_if(self.pipeline is not None, "RealSense is already connected", RuntimeError)
        # 设备发现与采集共用 SDK 上下文，避免 L515 仅采彩色时重置帧号。
        context, cfg = rs.context(), self.config
        stream_config = self._stream_config(rs, context)
        self.callback_error: Exception | None = None
        self.received_ns = [time.monotonic_ns()] * (2 if self.depth_enabled else 1)
        self.last_identity: tuple[int, ...] = ()

        pipeline = self.pipeline = rs.pipeline(context)
        completed = False
        try:
            profile = pipeline.start(stream_config, self.receive_frame)
            device = profile.get_device()
            if self.depth_enabled:
                self._configure_depth(rs, profile, device)
            if self.prioritize_fps:
                color, option = device.first_color_sensor(), rs.option.auto_exposure_priority
                if color.supports(option):
                    color.set_option(option, 0.0)

            self.color_intrinsics = _intrinsics(profile.get_stream(rs.stream.color), cfg.image_shape)
            for _ in range(cfg.warmup_frames):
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
        cfg, stream_config = self.config, rs.config()
        serials = [d.get_info(rs.camera_info.serial_number) for d in context.query_devices()]
        require(cfg.serial is not None or len(serials) == 1, "configure a RealSense serial", RuntimeError)
        self.active_serial = serial = cfg.serial if cfg.serial is not None else serials[0]
        require(isinstance(serial, str) and serial.strip() and serial in serials, f"missing RealSense {serial}")

        stream_config.enable_device(serial)
        stream_config.enable_stream(rs.stream.color, cfg.width, cfg.height, rs.format.bgr8, cfg.fps)
        if self.depth_enabled:
            stream_config.enable_stream(rs.stream.depth, cfg.width, cfg.height, rs.format.z16, cfg.fps)
        return stream_config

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
        intr, extr = (
            _intrinsics(stream, self.config.image_shape),
            stream.get_extrinsics_to(profile.get_stream(rs.stream.color)),
        )
        color_from_depth = np.eye(4)
        # librealsense 按列存储旋转矩阵，平移单位为米。
        color_from_depth[:3, :3], color_from_depth[:3, 3] = (
            np.asarray(extr.rotation).reshape(3, 3, order="F"),
            extr.translation,
        )
        self.depth_calibration = DepthCalibration(intr, float(depth_sensor.get_depth_scale()), color_from_depth)

    def receive_frame(self, queued):
        try:
            received_ns, frames = time.monotonic_ns(), queued.as_frameset()
            color = frames.get_color_frame()
            channels = (color, frames.get_depth_frame()) if self.depth_enabled else (color, )
            require(all(channels), "missing RealSense channel", RuntimeError)
            identity = tuple(frame.get_frame_number() for frame in channels)

            with self.condition:
                if self.callback_error is not None or identity == self.last_identity:
                    return
                last = self.last_identity or (-1, ) * len(identity)
                require(
                    all(current >= max(0, previous) for current, previous in zip(identity, last, strict=True)),
                    "RealSense counter decreased",
                    RuntimeError,
                )

                # 帧组里可能只更新一路，重复的通道沿用首次接收时间。
                self.received_ns = [
                    received_ns if frame_id != last[i] else self.received_ns[i]
                    for i, frame_id in enumerate(identity)
                ]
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
            oldest_ns = min(self.received_ns)
            if time.monotonic_ns() - oldest_ns >= SOURCE_STALL_TIMEOUT_NS:
                raise TimeoutError(f"RealSense stopped producing new {CHANNEL_NAMES[self.received_ns.index(oldest_ns)]}")
            if not self.pending:
                return None
            frames, identity, stamps = self.pending.popleft()

        bgr, shape = np.asarray(frames.get_color_frame().get_data()), self.config.image_shape
        reject_if(bgr.dtype != np.uint8 or bgr.shape != (*shape, 3), "expected uint8 color [H,W,3]")
        # 组合时钟取较早一路，避免高估整帧时效。
        sample: dict = {
            "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            "timestamp_ns": min(stamps),
            "color_frame_number": identity[0],
            "rgb_timestamp_ns": stamps[0],
        }
        if self.depth_enabled:
            depth = np.asarray(frames.get_depth_frame().get_data())
            reject_if(depth.dtype != np.uint16 or depth.shape != shape, "expected uint16 depth [H,W]")
            # SDK 会复用深度缓冲，彩色图已由 cvtColor 生成独立副本。
            sample.update(depth=depth.copy(), depth_frame_number=identity[1], depth_timestamp_ns=stamps[1])
        return sample

    def wait_for_frame(self) -> dict:
        while (frame := self.read()) is None:
            pass
        return frame

def run_camera(shared, config, metadata):
    configure_logging()
    cv2.setNumThreads(1)  # 独立相机进程只做通道交换，无需唤醒 OpenCV 线程池。
    frames = shared.camera
    camera = RealSenseCamera(config, depth_enabled="depth" in frames.field_names)
    with camera.stream():
        with metadata:
            metadata.send(camera.snapshot())
        while shared.is_running.value:
            if (frame := camera.read()) is not None:
                frames.write(**frame)
