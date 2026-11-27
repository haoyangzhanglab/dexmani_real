"""传感进程启停与会话资源回收。"""

import logging
import signal
import time
from collections.abc import Iterator
from contextlib import contextmanager

from dexmani_real.robot.commands import OperationCancelled, RobotError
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


@contextmanager
def collect_shutdown_error(
    state: SessionState, errors: list[tuple[str, BaseException]], stage: str,
) -> Iterator[None]:
    """先保留异常对象，等必要资源收尾后再格式化和报告。"""
    try:
        yield
    except BaseException as exc:  # noqa: BLE001 — 后续资源仍须关闭，调用方处理原始异常。
        errors.append((stage, exc))
        if isinstance(exc, KeyboardInterrupt):
            state.request_emergency_stop()


class SensorWorkers:
    def __init__(self, channels=None):
        self.channels = channels
        self.processes = []
        self._reported_exits = set()

    def start(self, process, *, may_start, ring=None, timeout_s=None) -> None:
        """传入超时时等待就绪，否则仅启动；失败后仍由本对象回收进程。"""
        allowed = may_start()
        self.check()
        if not allowed:
            raise OperationCancelled("sensor startup cancelled")
        self.processes.append(process)
        process.start()
        if timeout_s is not None:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                ready = ring.latest_sequence > 0
                allowed = may_start()
                self.check()
                if not allowed:
                    raise OperationCancelled(f"{process.name} startup cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if ready:
                    return
                time.sleep(min(0.05, remaining))
            raise RuntimeError(f"{process.name} failed to become ready")

    def check(self) -> None:
        for process in self.processes:
            exitcode = process.exitcode
            if exitcode is not None:
                self._reported_exits.add(process)
                raise RobotError(f"sensor worker {process.name} exited: exitcode={exitcode}")

    def shutdown(self, runtime_state: SessionState) -> None:
        """短时退出，必要时终止 sensor；仅保留实际未回收的句柄。"""
        if self.channels is not None:
            self.channels.is_running.value = False
        deadline = time.monotonic() + SENSOR_SHUTDOWN_TIMEOUT_S
        errors: list[tuple[str, BaseException]] = []
        unresolved = []

        def join_worker(process, timeout):
            try:
                process.join(timeout=timeout)
            except KeyboardInterrupt as exc:
                # 等待被打断仍要查看进程状态，并在必要时升级停止信号。
                runtime_state.request_emergency_stop()
                errors.append((process.name, exc))

        for process in self.processes:
            try:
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
            except BaseException as exc:
                if isinstance(exc, KeyboardInterrupt):
                    runtime_state.request_emergency_stop()
                errors.append((process.name, exc))
                if process.pid is not None and process.exitcode is None:
                    unresolved.append(process)
        self.processes = unresolved
        self._reported_exits.clear()
        if errors:
            for stage, error in errors[1:]:
                logger.error("worker %s shutdown failed", stage, exc_info=(type(error), error, error.__traceback__))
            raise errors[0][1]


def close_runtime(
    runtime_state: SessionState, robot=None, *, sensors=None, keyboard=None,
) -> list[tuple[str, BaseException]]:
    """请求停止并尝试关闭所有运行资源，按执行顺序返回原始异常。"""
    runtime_state.stop_signal.set()
    errors: list[tuple[str, BaseException]] = []
    if robot is not None:
        with collect_shutdown_error(runtime_state, errors, "robot_close"):
            robot.close()
    if keyboard is not None:
        with collect_shutdown_error(runtime_state, errors, "keyboard_stop"):
            keyboard.stop()
    if sensors is not None:
        with collect_shutdown_error(runtime_state, errors, "sensor_shutdown"):
            sensors.shutdown(runtime_state)
    return errors
