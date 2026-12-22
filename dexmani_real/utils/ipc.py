"""设备与传感器共用的进程启动方式和单写多读缓冲区。"""

import signal
import time
from contextlib import contextmanager
from multiprocessing import get_context, resource_tracker
from multiprocessing.process import BaseProcess

import numpy as np
from numpy.typing import DTypeLike

SPAWN = get_context("spawn")


def start_worker(process: BaseProcess) -> None:
    """终端中断和退出信号由父进程处理，子进程继续服务停机与断开请求。"""
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, ())
    try:
        # Python 3.10 首次启动资源跟踪器会解除这两个信号的屏蔽。
        resource_tracker.ensure_running()
        signal.pthread_sigmask(signal.SIG_SETMASK, previous | {signal.SIGINT, signal.SIGTERM})
        process.start()
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


@contextmanager
def try_lock(lock, timeout_s: float = 0):
    """有界持锁，默认立即返回是否成功。由调用点区分丢帧、沿用旧值和超时。"""
    acquired = lock.acquire(timeout=timeout_s) if timeout_s else lock.acquire(False)
    try:
        yield acquired
    finally:
        if acquired:
            lock.release()


class SharedHistory:
    """Linux x86_64 单写多读环形缓冲。序号从 1 开始，区间左闭右开。

    改自 ManiUniCon SharedMemoryRingBuffer。写端不等待，读端复制后复核覆盖。
    """

    def __init__(self, dtype: DTypeLike, capacity: int = 64):
        payload: np.dtype = np.dtype(dtype)
        self.field_names = tuple(payload.names or ())
        self._keys = frozenset(self.field_names)
        self.dtype = np.dtype(
            [("sequence", "<i8"), ("available_ns", "<i8"), *((key, payload[key]) for key in self.field_names)]
        )
        self.capacity = capacity
        self.buffer = SPAWN.RawArray("b", capacity * self.dtype.itemsize)
        self._sequence = SPAWN.RawValue("Q", 0)

    @property
    def latest_sequence(self) -> int:
        return self._sequence.value

    @property
    def _rows(self):
        return np.frombuffer(self.buffer, dtype=self.dtype)

    def write(self, **fields) -> int:
        if fields.keys() != self._keys:
            raise ValueError("incomplete shared sample")
        seq = self.latest_sequence + 1
        row = self._rows[seq % self.capacity]
        for name, value in fields.items():
            row[name] = value
        row["sequence"] = seq
        row["available_ns"] = time.monotonic_ns()
        self._sequence.value = seq
        return seq

    def read_range(self, start: int, stop: int, *, fields=None) -> np.ndarray:
        """fields 可只取时钟，避免在控制线程复制整段图像。预留正在写入的下一槽。"""
        if start < 1 or stop > self.latest_sequence + 1 or stop < start:
            raise IndexError((start, stop))
        rows = self._rows
        i, count = start % self.capacity, stop - start
        # 连续区间直接复制。按字段读取 RGB-D 时避免高级索引再分配一帧。
        contiguous = i + count <= self.capacity
        indices = slice(i, i + count) if contiguous else np.arange(start, stop) % self.capacity
        if fields is None:
            result = rows[indices].copy() if contiguous else rows[indices]
        else:
            names = ("sequence", "available_ns", *fields)
            result = np.empty(count, [(key, self.dtype[key]) for key in names])
            for key in names:
                result[key] = rows[key][indices]
        if self.latest_sequence - start >= self.capacity - 1:
            raise BufferError(f"sample {start} overwritten (latest {self.latest_sequence})")
        return result

    def latest_row(self):
        # 设备 connect 在发布首帧后才返回。
        seq = self.latest_sequence
        frame = self.read_range(seq, seq + 1)
        frame.flags.writeable = False
        return frame

    def read_sequence(self, sequence: int, *, fields=None) -> dict:
        sample = self.read_range(sequence, sequence + 1, fields=fields)[0]
        result = {}
        for key in self.field_names if fields is None else fields:
            value = sample[key]
            result[key] = value if isinstance(value, np.ndarray) else value.item()
        return result

    def latest(self, *, minimum_sequence: int = 1) -> tuple[dict, int] | None:
        seq = self.latest_sequence
        if seq < minimum_sequence:
            return None
        return self.read_sequence(seq), seq
