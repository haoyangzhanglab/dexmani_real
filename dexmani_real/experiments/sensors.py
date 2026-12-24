"""实验会话持有传感器进程。只在各自的数据或模型就绪后允许进入下一阶段。"""

from __future__ import annotations

import logging
import signal
import time
from collections.abc import Callable
from dataclasses import replace
from multiprocessing.process import BaseProcess
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.robots.commands import RobotError
from dexmani_real.utils.log import raise_cleanup_errors
from dexmani_real.utils.shared_memory import SPAWN, start_worker

if TYPE_CHECKING:
    from dexmani_real.configs.devices.sensors import CameraConfig, VRConfig
    from dexmani_real.geometry.camera import CameraSnapshot
    from dexmani_real.object_tracking.task import HOITrackingTask
    from dexmani_real.observations.streams import SensorChannels
    from dexmani_real.robots.authority import MotionAuthority

logger = logging.getLogger(__name__)

# 这些时限只约束进程启动。开始一轮后，HOI 首次得到完整场景有独立的时限。
CAMERA_START_TIMEOUT_S = 15.0
VR_START_TIMEOUT_S = 120.0
HOI_LOAD_TIMEOUT_S = 120.0

# L515 RGB-only 在首帧后立即关闭时，SDK stop 实测约 3.2 s；此预算独立于来源 TTL 和录制收尾。
SENSOR_SHUTDOWN_TIMEOUT_S = 5.0
WORKER_STOP_TIMEOUT_S = 1.0


class SensorWorkers:
    """控制线程监测进程退出，关闭时只回收本会话启动的进程。"""

    def __init__(self, channels: SensorChannels, check_startup: Callable[[], None]):
        self.channels = channels
        self.check_startup = check_startup
        self.processes: list[BaseProcess] = []
        self._reported_exits: set[BaseProcess] = set()

    def start_camera(
        self, config: CameraConfig, extrinsics: Callable[[str], np.ndarray | None] | None
    ) -> CameraSnapshot:
        from dexmani_real.cameras.realsense import run_camera

        frames = self.channels.camera
        if frames is None:
            raise ValueError("camera channel is disabled")
        # 相机参数只传一次。首帧就绪时子进程已发完参数并关闭写端。
        reader, writer = SPAWN.Pipe(duplex=False)
        with reader:
            with writer:
                process = SPAWN.Process(name="camera", target=run_camera, args=(self.channels, config, writer))
                self._start(process, lambda: frames.latest_sequence > 0, CAMERA_START_TIMEOUT_S)
            camera: CameraSnapshot = reader.recv()
        transform = extrinsics(camera.serial) if extrinsics is not None else None
        return replace(camera, T_xarm_base_from_color=transform)

    def start_vr(self, config: VRConfig, *, hand_enabled: bool) -> None:
        from dexmani_real.teleoperators.vr.stream import run_vr

        samples = self.channels.vr
        if samples is None:
            raise ValueError("VR channel is disabled")
        process = SPAWN.Process(
            name="vr", target=run_vr, args=(self.channels, config), kwargs={"hand_enabled": hand_enabled}
        )
        self._start(process, lambda: samples.latest_sequence > 0, VR_START_TIMEOUT_S)

    def start_hoi(self, camera: CameraSnapshot, task: HOITrackingTask, fps: int) -> None:
        from dexmani_real.object_tracking.online import run_hoi_worker

        ready = self.channels.hoi_ready
        if ready is None:
            raise ValueError("HOI channel is disabled")
        process = SPAWN.Process(name="hoi", target=run_hoi_worker, args=(self.channels, camera, task, fps))
        # 首次跟踪依赖控制轮的请求，此处只等模型可用。
        self._start(process, lambda: bool(ready.value), HOI_LOAD_TIMEOUT_S)

    def _start(self, process: BaseProcess, ready: Callable[[], bool], timeout_s: float) -> None:
        self.check_startup()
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
