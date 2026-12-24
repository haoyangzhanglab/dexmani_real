"""命令行信号处理与设备关闭顺序。"""

import os
import signal
from collections.abc import Callable
from contextlib import ExitStack
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dexmani_real.robots.authority import MotionAuthority


class BackgroundShutdownTimeout(TimeoutError):
    """设备已关闭，CLI 可结束仍卡在收尾中的后台线程。"""


def run_session_cli(run: Callable[[Callable[[], bool]], int | None], *, defer_sigint: bool = False) -> int:
    """信号只置标志，控制线程负责停机。独立手部检查还需等在途写入回执再响应 Ctrl+C。"""
    interrupted = 0

    def request_termination(signum, _frame):
        nonlocal interrupted
        interrupted = signum

    signals = (signal.SIGINT, signal.SIGTERM) if defer_sigint else (signal.SIGTERM,)
    with ExitStack() as cleanup:
        for sig in signals:
            previous = signal.signal(sig, request_termination)
            cleanup.callback(signal.signal, sig, previous)
        try:
            result = run(lambda: bool(interrupted))
        except BackgroundShutdownTimeout:
            # 只有会话确认设备已关闭且后台线程超时后，才能跳过解释器的无限等待。
            os._exit(1)
    return result or (128 + interrupted if interrupted else 0)


def close_runtime(motion: "MotionAuthority", robot, *, keyboard, sensors=None) -> list[tuple[str, BaseException]]:
    """请求停止并尝试关闭所有运行资源，按执行顺序返回原始异常。"""
    errors: list[tuple[str, BaseException]] = []
    with motion.cleanup_stage(errors, "shutdown_stop"):
        motion.stop_signal.set()
    with motion.cleanup_stage(errors, "robot_close"):
        robot.close()
    with motion.cleanup_stage(errors, "keyboard_stop"):
        keyboard.stop()
    if sensors is not None:
        with motion.cleanup_stage(errors, "sensor_shutdown"):
            sensors.shutdown(motion)
    return errors
