"""设备和传感进程由父进程按顺序停止。"""

import signal
from multiprocessing import resource_tracker
from multiprocessing.process import BaseProcess


def start_worker(process: BaseProcess) -> None:
    """让 CLI 独自响应进程组 SIGTERM，子进程继续处理停机和断开请求。"""
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, ())
    try:
        # Python 3.10 首次启动资源跟踪器时会解除 SIGTERM 屏蔽，须在设置继承掩码之前完成。
        resource_tracker.ensure_running()
        signal.pthread_sigmask(signal.SIG_SETMASK, previous | {signal.SIGTERM})
        process.start()
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)
