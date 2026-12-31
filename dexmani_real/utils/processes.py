import signal
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from multiprocessing import get_context, resource_tracker
from multiprocessing.process import BaseProcess
from dexmani_real.utils import SERVICE_POLL_S, reject_if

SPAWN = get_context("spawn")
TerminationCheck = Callable[[], bool]

class BackgroundShutdownTimeout(TimeoutError):
    """设备已关闭，后台工作未能在时限内结束。"""

@contextmanager
def handle_sigterm(external: TerminationCheck | None = None) -> Iterator[TerminationCheck]:
    """信号处理器只置位，停机和清理由控制线程执行。"""
    sigterm_received = False

    def on_sigterm(_signum, _frame):
        nonlocal sigterm_received
        sigterm_received = True

    def requested() -> bool:
        return sigterm_received or (external is not None and external())

    prev_handler = signal.signal(signal.SIGTERM, on_sigterm)
    try:
        yield requested
    finally:
        signal.signal(signal.SIGTERM, prev_handler)

def start_worker(process: BaseProcess) -> None:
    # 父进程协调停机，子进程要能继续接收断开请求。
    prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, ())
    try:
        # Python 3.10 首次启动资源跟踪器会解除信号屏蔽。
        resource_tracker.ensure_running()
        signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask | {signal.SIGINT, signal.SIGTERM})
        process.start()
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)

def join_worker(
    process: BaseProcess | None, timeout: float,
    *, kill_after: float | None = None,
) -> int | None:
    if not process or process.pid is None:
        return None

    process.join(timeout)

    # 机械臂 SDK 必须自行退出，只有显式设置 kill_after 才允许强制结束。
    if process.is_alive() and kill_after is not None:
        process.kill()
        process.join(kill_after)

    reject_if(process.exitcode is None, f"{process.name}: shutdown unresolved", TimeoutError)
    return process.exitcode

class DeviceProcess:
    """单次连接的 SDK 子进程。臂和手各自决定何时停机、是否允许强制退出。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.pipe, self.child_pipe = SPAWN.Pipe()
        self.process: BaseProcess | None = None

    def launch(self, name: str, target: Callable, *args) -> None:
        reject_if(self.process is not None or self.pipe.closed, f"{name} is single-use", RuntimeError)
        # 父进程启动后即关闭子端，才能在子进程退出时读到 EOF。
        with self.child_pipe:
            self.process = SPAWN.Process(name=name, target=target, args=(self.cfg, *args, self.child_pipe))
            start_worker(self.process)

    def close_handles(self) -> None:
        if self.process is not None:
            self.process.close()
            self.process = None
        self.child_pipe.close()
        self.pipe.close()

def wait_owner(poll, deadline: int, check, stage: str) -> None:
    # 分段等待以响应取消，收到回复后由调用方复核时限。
    while True:
        remaining_ns = max(0, deadline - time.monotonic_ns())
        if poll(min(SERVICE_POLL_S, remaining_ns / 1e9)):
            return

        check()
        reject_if(time.monotonic_ns() >= deadline, f"{stage}: device reply timeout", TimeoutError)
