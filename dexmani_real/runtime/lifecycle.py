"""命令行信号、设备和后台任务的关闭顺序。"""

from __future__ import annotations

import os
import signal
from typing import TYPE_CHECKING

from dexmani_real.robot.authority import MotionAuthority

if TYPE_CHECKING:
    from collections.abc import Callable
    from concurrent.futures import Future

    from dexmani_real.runtime.recorder import EpisodeRecorder


class BackgroundShutdownTimeout(TimeoutError):
    """设备已关闭，CLI 可结束仍卡在收尾中的后台线程。"""


def check_background_shutdown(
    devices_closed: bool,
    recorder: EpisodeRecorder | None,
    errors: list[tuple[str, BaseException]],
    *,
    model_close: Future | None = None,
) -> None:
    """设备关闭且写盘已完成或已超时，才允许 CLI 放弃等待仍未退出的后台线程。"""
    if not devices_closed:
        return
    pending = []
    if recorder is not None and recorder.writer_pending:
        if recorder.completion is None or not recorder.completion.timed_out:
            return
        pending.append("recording writer")
    if model_close is not None and not model_close.done():
        pending.append("policy model")
    if pending:
        raise BackgroundShutdownTimeout(f"still active: {', '.join(pending)}") from errors[0][1]


def run_session_cli(run: Callable[[Callable[[], bool]], int | None]) -> int:
    """命令行独占 SIGTERM。信号处理器只置标志，设备和录制由控制线程依序关闭。"""
    terminated = False

    def request_termination(_signum, _frame):
        nonlocal terminated
        terminated = True

    previous = signal.signal(signal.SIGTERM, request_termination)
    try:
        result = run(lambda: terminated) or 0
    except BackgroundShutdownTimeout:
        # 只有会话确认设备已关闭且后台线程超时后，才能跳过解释器的无限等待。
        os._exit(1)
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 128 + signal.SIGTERM if terminated and result == 0 else result


def close_runtime(
    motion: MotionAuthority, robot=None, *, sensors=None, keyboard=None, timing=None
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
    if timing is not None:
        with motion.cleanup_stage(errors, "timing_output"):
            timing.write()
    return errors
