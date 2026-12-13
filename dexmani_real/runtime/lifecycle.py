"""试次录制处置、传感进程启停与会话资源回收。"""

from __future__ import annotations

import logging
import signal
import time
from typing import TYPE_CHECKING

from dexmani_real.robot.commands import OperationCancelled, RobotError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Literal

    from dexmani_real.config.sensor import CameraConfig, VRConfig
    from dexmani_real.data.recorder import EpisodeRecorder
    from dexmani_real.geometry.camera import CameraSnapshot
    from dexmani_real.robot.authority import MotionAuthority
    from dexmani_real.runtime.state import SessionState

logger = logging.getLogger(__name__)

CAMERA_READY_TIMEOUT_S = 15.0
POINTCLOUD_READY_TIMEOUT_S = 30.0
VR_READY_TIMEOUT_S = 120.0
# L515 RGB-only 在首帧后立即关闭时，SDK stop 实测约 3.2 s；此预算独立于来源 TTL 和录制收尾。
SENSOR_SHUTDOWN_TIMEOUT_S = 5.0
WORKER_STOP_TIMEOUT_S = 1.0


class BackgroundShutdownTimeout(TimeoutError):
    """设备已关闭，CLI 可结束仍卡在收尾中的后台线程。"""


class SensorWorkers:
    def __init__(self, channels=None):
        self.channels = channels
        self.processes = []
        self._reported_exits = set()

    def start_camera(
        self, ctx, config: CameraConfig, calibration_path: str | Path | None, *, may_start: Callable[[], bool],
        extrinsics: Literal["required", "optional"] | None,
    ) -> CameraSnapshot:
        from dexmani_real.calibration.camera.extrinsics import load_camera_extrinsics
        from dexmani_real.geometry.camera import CameraSnapshot
        from dexmani_real.sensor.realsense import run_camera

        channels = self.channels
        # 相机参数只传一次。首帧就绪时子进程已发完参数并关闭写端。
        reader, writer = ctx.Pipe(duplex=False)
        with reader:
            with writer:
                self.start(
                    ctx.Process(name="camera", target=run_camera, args=(channels, config, writer)),
                    ring=channels.camera_ring, timeout_s=CAMERA_READY_TIMEOUT_S, may_start=may_start,
                )
            serial, color, scale = reader.recv()
        transform = None
        if extrinsics is not None:
            transform = load_camera_extrinsics(serial, calibration_path, optional=extrinsics == "optional")
        return CameraSnapshot(serial, color, scale, transform)

    def start_vr(self, ctx, config: VRConfig, *, hand_enabled: bool, may_start: Callable[[], bool]) -> None:
        from dexmani_real.sensor.vr import run_vr

        self.start(
            ctx.Process(name="vr", target=run_vr, args=(self.channels, config),
                        kwargs={"hand_enabled": hand_enabled}),
            ring=self.channels.vr_ring, timeout_s=VR_READY_TIMEOUT_S, may_start=may_start,
        )

    def start(self, process, *, may_start, ring=None, timeout_s=None) -> None:
        """传入超时时等待就绪，否则仅启动；失败后仍由本对象回收进程。"""
        allowed = may_start()
        self.check()
        if not allowed:
            raise OperationCancelled("sensor startup cancelled")
        self.processes.append(process)
        process.start()
        if timeout_s is None:
            return
        deadline = time.monotonic() + timeout_s
        while True:
            allowed = may_start()
            self.check()
            if not allowed:
                raise OperationCancelled(f"{process.name} startup cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"{process.name} failed to become ready")
            if ring.latest_sequence > 0:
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
        if self.channels is not None:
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
                terminated = killed = False
                if process.is_alive():
                    process.terminate()
                    terminated = True
                    join_worker(process, WORKER_STOP_TIMEOUT_S)
                if process.is_alive():
                    process.kill()
                    killed = True
                    join_worker(process, WORKER_STOP_TIMEOUT_S)
                exitcode = process.exitcode
                if exitcode is None:
                    raise RuntimeError(f"process {process.name} could not be confirmed stopped")
                if exitcode == 0 or process in self._reported_exits:
                    continue
                # 升级 kill 后，退出仍可能由先前尝试的 SIGTERM 引起。
                if not (
                    terminated and exitcode == -signal.SIGTERM
                    or killed and exitcode == -signal.SIGKILL
                ):
                    raise RuntimeError(f"worker {process.name}: exitcode={exitcode}")
                logger.warning("worker %s terminated during shutdown: exitcode=%s", process.name, exitcode)
        self.processes = [p for p in self.processes if p.pid is not None and p.exitcode is None]
        self._reported_exits.clear()
        if errors:
            for stage, error in errors[1:]:
                logger.error("worker %s shutdown failed", stage, exc_info=(type(error), error, error.__traceback__))
            raise errors[0][1]


def close_runtime(
    motion: MotionAuthority, robot=None, *, sensors=None, keyboard=None,
) -> list[tuple[str, BaseException]]:
    """请求停止并尝试关闭所有运行资源，按执行顺序返回原始异常。"""
    errors: list[tuple[str, BaseException]] = []
    with motion.cleanup_stage(errors, "shutdown_stop"):
        motion.stop_signal.set()
    if robot is not None:
        with motion.cleanup_stage(errors, "robot_close"):
            robot.close()
    if keyboard is not None:
        with motion.cleanup_stage(errors, "keyboard_stop"):
            keyboard.stop()
    if sensors is not None:
        with motion.cleanup_stage(errors, "sensor_shutdown"):
            sensors.shutdown(motion)
    return errors


def close_session(
    state: SessionState, robot, *, sensors, keyboard, recorder: EpisodeRecorder | None,
    reason: str | None, errors: list[tuple[str, BaseException]],
) -> tuple[bool, list[tuple[str, BaseException]]]:
    """先停设备，再处置录制。按顺序登记全部错误，返回录制错误供试次归因。"""
    motion = state.motion
    recording_errors: list[tuple[str, BaseException]] = []

    def interrupted(exc):
        motion.request_emergency_stop()
        errors.append(("recording_wait", exc))

    try:
        device_errors = close_runtime(motion, robot, sensors=sensors, keyboard=keyboard)
        errors.extend(device_errors)
    finally:
        with motion.cleanup_stage(recording_errors, "recording_finalize"):
            state.finish_recording(recorder, reason, on_interrupt=interrupted)
        if recorder is not None and recorder.completion is not None:
            recording_errors.extend(recorder.completion.secondary_errors)
        # 即使设备关闭被中断，外层收尾仍能获知录制失败。
        errors.extend(recording_errors)
    return not device_errors, recording_errors
