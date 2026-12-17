"""按观测模态分配共享帧。子进程只接收通道，主进程独占启停和回收。"""

import logging
import signal
import time
from collections.abc import Callable
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Literal, cast

import numpy as np

from dexmani_real.configs.perception import HOI_NUM_POINTS
from dexmani_real.configs.sensor import CameraConfig
from dexmani_real.devices.authority import MotionAuthority
from dexmani_real.devices.commands import RobotError
from dexmani_real.devices.vr.preprocessor import VR_DTYPE
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.utils.ipc import SPAWN, SharedSnapshot, start_worker
from dexmani_real.utils.log import raise_cleanup_errors

logger = logging.getLogger(__name__)

# L515 RGB-only 在首帧后立即关闭时，SDK stop 实测约 3.2 s；此预算独立于来源 TTL 和录制收尾。
SENSOR_SHUTDOWN_TIMEOUT_S = 5.0
WORKER_STOP_TIMEOUT_S = 1.0


class SensorChannels:
    def __init__(
        self,
        *,
        camera: CameraConfig | None = None,
        depth_enabled: bool = True,
        vr: bool = False,
        pointcloud_num_points: int | None = None,
        derived_camera_fields: tuple[str, ...] = (),
        hoi: bool = False,
    ):
        self.camera = None
        self.camera_clocks = ("timestamp_ns", "rgb_timestamp_ns") + (("depth_timestamp_ns",) if depth_enabled else ())
        if camera is not None:
            shape = camera.image_shape
            fields: list[tuple] = [(key, "<u8") for key in self.camera_clocks]
            fields.append(("rgb", "u1", (*shape, 3)))
            if depth_enabled:
                fields.append(("depth", "<u2", shape))
            self.camera = SharedSnapshot(np.dtype(fields, align=True))

        self.vr = SharedSnapshot(VR_DTYPE) if vr else None
        # VR worker 是唯一写者，断开即推进，下一份数据可能尚未发布。
        self.vr_connection_epoch = SPAWN.RawValue("Q", 0) if vr else None
        # 派生结果总是保留来源时刻。只有模型或写盘需要时才附带图像。
        self.derived_camera_fields = (*self.camera_clocks, *derived_camera_fields)
        camera_fields: list[tuple] = [("source_camera_sequence", "<u8")]
        if pointcloud_num_points is not None or hoi:
            assert self.camera is not None
            camera_fields.extend((key, self.camera.dtype[key]) for key in self.derived_camera_fields)
        self.pointcloud = None
        if pointcloud_num_points is not None:
            fields = [("valid", "?"), ("point_cloud", "<f4", (pointcloud_num_points, 6)), *camera_fields]
            self.pointcloud = SharedSnapshot(np.dtype(fields, align=True))

        self.hoi = self.hoi_request = self.hoi_ready = None
        if hoi:
            self.hoi = SharedSnapshot(
                [("request_sequence", "u8"), ("object_pointcloud", "f4", (HOI_NUM_POINTS, 3)), *camera_fields]
            )
            self.hoi_request = SharedSnapshot([("active", "?"), ("after_ns", "u8"), ("after_sequence", "u8")])
            self.hoi_ready = SPAWN.RawValue("b", False)

        self.is_running = SPAWN.RawValue("b", True)

    def request_hoi(self, *, active: bool) -> None:
        """每次启停都发布新序号，旧跟踪任务即使晚到也无法进入新一轮。"""
        assert self.hoi_request is not None and self.camera is not None
        self.hoi_request.write(active=active, after_ns=time.monotonic_ns(), after_sequence=self.camera.latest_sequence)

    def read_camera(self, *, fields: tuple[str, ...]) -> dict | None:
        """空字段只读取相机来源时间和序号。"""
        camera = cast(SharedSnapshot, self.camera)
        result = camera.read(fields=(*self.camera_clocks, *fields))
        if result is None:
            return None
        data, sequence = result
        data["sequence_id"] = sequence
        data["timestamp_ns"] = int(data["timestamp_ns"])
        return data

    def read_cloud(self, *, fields: tuple[str, ...] = ()) -> dict | None:
        """场景点云只用最新结果，物体点云只接受当前跟踪请求。元数据轮询不复制图像。"""
        source = self.hoi if self.hoi is not None else self.pointcloud
        assert source is not None
        status = "request_sequence" if self.hoi is not None else "valid"
        result = source.read(
            fields=(status, "source_camera_sequence", *self.camera_clocks, *fields),
            minimum_sequence=source.latest_sequence if self.hoi is None else 1,
        )
        if result is None:
            return None
        cloud, _ = result
        if self.hoi_request is not None and cloud["request_sequence"] != self.hoi_request.latest_sequence:
            return None
        return cloud


class SensorWorkers:
    def __init__(self, channels, check_startup: Callable[[], None]):
        self.channels = channels
        self.check_startup = check_startup
        self.processes: list[BaseProcess] = []
        self._reported_exits: set[BaseProcess] = set()

    def start_camera(
        self,
        config: CameraConfig,
        calibration_path: str | Path | None,
        *,
        extrinsics: Literal["required", "optional"] | None,
    ) -> CameraSnapshot:
        from dexmani_real.configs.calibration_io import load_camera_extrinsics
        from dexmani_real.devices.camera import run_camera

        # 相机参数只传一次。首帧就绪时子进程已发完参数并关闭写端。
        reader, writer = SPAWN.Pipe(duplex=False)
        with reader:
            with writer:
                self.start("camera", run_camera, config, writer)
            serial, color, scale = reader.recv()
        transform = None
        if extrinsics is not None:
            transform = load_camera_extrinsics(serial, calibration_path, optional=extrinsics == "optional")
        return CameraSnapshot(serial, color, scale, transform)

    def start(self, name: Literal["camera", "pointcloud", "hoi", "vr"], target, *args, **kwargs) -> None:
        """相机、点云和 VR 等首帧。HOI 必须先等模型就绪，开始试次后才会有帧。"""
        channels = self.channels
        timeout_s, ready = {
            "camera": (15.0, lambda: channels.camera.latest_sequence),
            "pointcloud": (30.0, lambda: channels.pointcloud.latest_sequence),
            "hoi": (120.0, lambda: channels.hoi_ready.value),
            "vr": (120.0, lambda: channels.vr.latest_sequence),
        }[name]
        self.check_startup()
        process = SPAWN.Process(name=name, target=target, args=(channels, *args), kwargs=kwargs)
        self.processes.append(process)
        start_worker(process)
        deadline = time.monotonic() + timeout_s
        while True:
            self.check_startup()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{process.name} failed to become ready within {timeout_s:g}s")
            if ready():
                return
            time.sleep(min(0.05, remaining))

    def check(self) -> None:
        for process in self.processes:
            exitcode = process.exitcode
            if exitcode is not None:
                self._reported_exits.add(process)
                raise RobotError(f"sensor worker {process.name} exited: exitcode={exitcode}")

    def shutdown(self, motion: MotionAuthority) -> None:
        """短时退出，必要时终止 sensor；仅保留实际未回收的句柄。"""
        errors: list[tuple[str, BaseException]] = []
        with motion.cleanup_stage(errors, "sensor_stop"):
            self.channels.is_running.value = False
        deadline = time.monotonic() + SENSOR_SHUTDOWN_TIMEOUT_S

        def join_worker(process, timeout):
            try:
                process.join(timeout=timeout)
            except KeyboardInterrupt as exc:
                # 等待被打断仍要查看进程状态，并在必要时升级停止信号。
                motion.request_emergency_stop()
                errors.append((process.name, exc))

        for process in self.processes:
            with motion.cleanup_stage(errors, process.name):
                if process.pid is None:
                    continue
                join_worker(process, max(0.0, deadline - time.monotonic()))
                forced = process.is_alive()
                if forced:
                    process.kill()
                    join_worker(process, WORKER_STOP_TIMEOUT_S)
                exitcode = process.exitcode
                if exitcode is None:
                    raise RuntimeError(f"process {process.name} could not be confirmed stopped")
                if exitcode == 0 or process in self._reported_exits:
                    continue
                if not forced or exitcode != -signal.SIGKILL:
                    raise RuntimeError(f"worker {process.name}: exitcode={exitcode}")
                logger.warning("worker %s terminated during shutdown: exitcode=%s", process.name, exitcode)
        self.processes = [p for p in self.processes if p.pid is not None and p.exitcode is None]
        self._reported_exits.clear()
        raise_cleanup_errors("worker", errors)
