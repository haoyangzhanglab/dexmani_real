import signal
import time
from multiprocessing import get_context, resource_tracker
from multiprocessing.process import BaseProcess
from dexmani_real.utils import SERVICE_POLL_S, reject_if

SPAWN = get_context("spawn")

def start_worker(process: BaseProcess) -> None:
    # 由父进程处理中断和退出，子进程仍需响应停机和断开请求。
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, ())
    try:
        # Python 3.10 首次启动资源跟踪器会解除信号屏蔽，须在设置掩码前启动。
        resource_tracker.ensure_running()
        signal.pthread_sigmask(signal.SIG_SETMASK, previous | {signal.SIGINT, signal.SIGTERM})
        process.start()
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)

def join_worker(process, timeout, *, kill_after=None):
    # 机械臂的 SDK 必须自行退出，只有允许强制结束的进程才设置 kill_after。
    if process and process.pid is not None:
        process.join(timeout)
        if process.is_alive() and kill_after is not None:
            process.kill()
            process.join(kill_after)
        reject_if(process.exitcode is None, f"{process.name}: shutdown unresolved", TimeoutError)
        return process.exitcode
    return None

class DeviceProcess:
    """单次连接的 SDK 子进程。臂和手各自决定何时停机、是否允许强制退出。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.pipe, self.child_pipe = SPAWN.Pipe()
        self.process: BaseProcess | None = None

    def launch(self, name, target, *args):
        reject_if(self.process is not None or self.pipe.closed, f"{name} is single-use", RuntimeError)
        with self.child_pipe:
            self.process = SPAWN.Process(name=name, target=target, args=(self.cfg, *args, self.child_pipe))
            start_worker(self.process)

    def close_handles(self):
        if self.process is not None:
            self.process.close()
            self.process = None
        self.child_pipe.close()
        self.pipe.close()

def wait_owner(poll, deadline, check, stage):
    # 等待回执期间仍要检查取消，收到回复后由调用方核对最终时限。
    while not poll(min(SERVICE_POLL_S, max(0, deadline - time.monotonic_ns()) / 1e9)):
        check()
        reject_if(time.monotonic_ns() >= deadline, f"{stage}: device reply timeout", TimeoutError)
