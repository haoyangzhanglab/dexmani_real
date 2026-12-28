import signal
import time
from contextlib import contextmanager
from multiprocessing import get_context, resource_tracker
from multiprocessing.process import BaseProcess
import numpy as np
from numpy.typing import DTypeLike
from dexmani_real.utils import SERVICE_POLL_S, reject_if, require

SPAWN = get_context("spawn")
SAMPLE_HEADER = (("sequence", "<i8"), ("available_ns", "<i8"))

def sample_dtype(payload: np.dtype) -> np.dtype:
    """共享内存和 Raw 都按字段顺序紧密存储，不带设备结构体的对齐填充。"""
    return np.dtype([*SAMPLE_HEADER, *((key, payload[key]) for key in payload.names or ())])

def start_worker(process: BaseProcess) -> None:
    # 由父进程处理中断和退出，子进程仍需响应停机和断开请求。
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, ())
    try:
        resource_tracker.ensure_running()  # Python 3.10 首次启动资源跟踪器会解除这两个信号的屏蔽。
        signal.pthread_sigmask(signal.SIG_SETMASK, previous | {signal.SIGINT, signal.SIGTERM})
        process.start()
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)

@contextmanager
def try_lock(lock, timeout_s: float = 0):
    # 抢锁失败时由调用方决定丢帧、沿用旧值或报超时。
    acquired = lock.acquire(timeout=timeout_s) if timeout_s else lock.acquire(False)
    try:
        yield acquired
    finally:
        if acquired:
            lock.release()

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

class SharedMemoryRingBuffer:
    """Linux x86_64 单写多读环形缓冲。序号从 1 开始，区间左闭右开。
    改自 ManiUniCon SharedMemoryRingBuffer。写端不等待，读端复制后复核覆盖。
    """

    def __init__(self, dtype: DTypeLike, capacity: int = 64):
        payload: np.dtype = np.dtype(dtype)
        reject_if(capacity < 2, "capacity must allow a published sample and a writing slot")
        if not payload.names or payload.hasobject:
            raise ValueError("shared samples require named fields without Python objects")
        self.field_names, self.capacity = payload.names, capacity
        self._keys = frozenset(self.field_names)
        self.dtype = sample_dtype(payload)
        self.buffer, self._sequence = (
            SPAWN.RawArray("b", capacity * self.dtype.itemsize),
            SPAWN.RawValue("Q", 0),
        )

    @property
    def latest_sequence(self) -> int:
        return self._sequence.value

    def write(self, **fields) -> None:
        require(fields.keys() == self._keys, "incomplete shared sample")
        seq = self.latest_sequence + 1
        row = np.frombuffer(self.buffer, dtype=self.dtype)[seq % self.capacity]
        for name, value in fields.items():
            row[name] = value
        row["sequence"], row["available_ns"] = seq, time.monotonic_ns()
        self._sequence.value = seq

    def _check_retained(self, start: int, latest: int) -> None:
        # 下一个槽可能正在写入，发布序号尚未推进，不能把它当成可读的最老样本。
        reject_if(latest - start >= self.capacity - 1, f"sample {start} overwritten (latest {latest})", BufferError)

    def read_range(self, start: int, stop: int, *, fields=None) -> np.ndarray:
        """读取 [start, stop) 的独立快照。可只取时钟，避免在控制线程复制整段图像。"""
        latest = self.latest_sequence
        reject_if(start < 1 or stop > latest + 1 or stop < start, (start, stop), IndexError)
        # 先拒绝已覆盖的区间，避免按积压量分配内存。
        self._check_retained(start, latest)

        rows, indices = np.frombuffer(self.buffer, dtype=self.dtype), np.arange(start, stop) % self.capacity
        if fields is None:
            # 按整行复制，避免逐字段拷贝密集触觉数据。
            result = rows.view((np.void, self.dtype.itemsize))[indices].view(self.dtype)
        else:
            names = ("sequence", "available_ns", *fields)
            result = np.empty(stop - start, [(key, self.dtype[key]) for key in names])
            for key in names:
                result[key] = rows[key][indices]

        # 复制期间写端不会等待，返回前要再次确认样本尚未被覆盖。
        self._check_retained(start, self.latest_sequence)
        return result

    def latest_row(self) -> np.void:
        seq = self.latest_sequence  # 设备 connect 在发布首帧后才返回。
        frame = self.read_range(seq, seq + 1)
        frame.flags.writeable = False
        return frame[0]

    def read_sequence(self, sequence: int, *, fields=None) -> dict:
        sample = self.read_range(sequence, sequence + 1, fields=fields)[0]
        return dict(zip(
            self.field_names if fields is None else fields,
            sample.item()[len(SAMPLE_HEADER):],
            strict=True,
        ))
