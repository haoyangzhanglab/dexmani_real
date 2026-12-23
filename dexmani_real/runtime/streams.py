"""按观测模态分配共享帧。子进程只接收通道，主进程独占启停和回收。"""

import logging
import signal
import time
from collections.abc import Callable
from dataclasses import replace
from multiprocessing.process import BaseProcess
from typing import Literal

import numpy as np

from dexmani_real.configs.perception import HOI_NUM_POINTS
from dexmani_real.configs.sensor import CameraConfig
from dexmani_real.devices.authority import MotionAuthority
from dexmani_real.devices.commands import RobotError
from dexmani_real.devices.vr.preprocessor import VR_DTYPE
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.perception.alignment import HISTORY_SAMPLES
from dexmani_real.storage.schema import TICK_DTYPE
from dexmani_real.utils.ipc import SPAWN, SharedHistory, start_worker
from dexmani_real.utils.log import raise_cleanup_errors

logger = logging.getLogger(__name__)

# L515 RGB-only 在首帧后立即关闭时，SDK stop 实测约 3.2 s；此预算独立于来源 TTL 和录制收尾。
SENSOR_SHUTDOWN_TIMEOUT_S = 5.0
WORKER_STOP_TIMEOUT_S = 1.0


class SensorChannels:
    def __init__(self, *, camera: CameraConfig | None, vr: bool, depth_enabled: bool = True, hoi: bool = False):
        self.camera = None
        self.camera_clocks = ("timestamp_ns", "rgb_timestamp_ns") + (("depth_timestamp_ns",) if depth_enabled else ())
        if camera is not None:
            shape = camera.image_shape
            fields: list[tuple] = [(key, "<u8") for key in self.camera_clocks]
            fields.extend((key, "<i8") for key in ("color_frame_number", "color_drops", "depth_drops", "queue_drops"))
            fields.append(("rgb", "u1", (*shape, 3)))
            if depth_enabled:
                fields.append(("depth_frame_number", "<i8"))
                fields.append(("depth", "<u2", shape))
            self.camera = SharedHistory(np.dtype(fields), capacity=max(HISTORY_SAMPLES + 2, 2 * camera.fps + 4))

        self.vr = SharedHistory(VR_DTYPE, capacity=320) if vr else None
        # VR worker 是唯一写者，断开即推进，下一份数据可能尚未发布。
        self.vr_connection_epoch = SPAWN.RawValue("Q", 0) if vr else None
        self.is_running = SPAWN.RawValue("b", True)

        # 点云的 sequence_id 和时钟始终来自原相机帧，独立于点云自身的发布序号。
        self.cloud = self.hoi_request = self.hoi_ready = None
        if hoi:
            assert self.camera is not None
            self.hoi_request = SharedHistory([("active", "?"), ("after_ns", "u8"), ("after_sequence", "u8")])
            self.hoi_ready = SPAWN.RawValue("b", False)
            self.cloud = SharedHistory(
                [
                    ("request_sequence", "u8"),
                    ("object_pointcloud", "f4", (HOI_NUM_POINTS, 3)),
                    ("sequence_id", "<i8"),
                    ("timestamp_ns", "<i8"),
                ]
            )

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


def capture_tick(streams, planned_ns=0, phase=""):
    """冻结每路当拍可见的末尾序号，稍后的设备刷新只影响控制检查。"""
    tick = np.zeros((), TICK_DTYPE)
    tick["planned_ns"], tick["phase"] = planned_ns, phase
    tick["control_ns"] = time.monotonic_ns()
    for name, stream in streams.items():
        tick[name + "_sequence"] = stream.latest_sequence
    tick["cutoff_ns"] = time.monotonic_ns()
    return tick


class SensorWorkers:
    def __init__(self, channels, check_startup: Callable[[], None]):
        self.channels = channels
        self.check_startup = check_startup
        self.processes: list[BaseProcess] = []
        self._reported_exits: set[BaseProcess] = set()

    def start_camera(
        self, config: CameraConfig, extrinsics: Callable[[str], np.ndarray | None] | None
    ) -> CameraSnapshot:
        from dexmani_real.devices.camera import run_camera

        # 相机参数只传一次。首帧就绪时子进程已发完参数并关闭写端。
        reader, writer = SPAWN.Pipe(duplex=False)
        with reader:
            with writer:
                self.start("camera", run_camera, config, writer)
            camera: CameraSnapshot = reader.recv()
        transform = extrinsics(camera.serial) if extrinsics is not None else None
        return replace(camera, T_xarm_base_from_color=transform)

    def start(self, name: Literal["camera", "hoi", "vr"], target, *args, **kwargs) -> None:
        """相机、点云和 VR 等首帧。HOI 必须先等模型就绪，开始试次后才会有帧。"""
        channels = self.channels
        timeout_s, ready = {
            "camera": (15.0, lambda: channels.camera.latest_sequence),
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
