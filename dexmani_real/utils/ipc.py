"""设备与传感器共用的进程启动方式和单写多读缓冲区。"""

import signal
from contextlib import contextmanager
from multiprocessing import get_context, resource_tracker
from multiprocessing.process import BaseProcess

import numpy as np
from numpy.typing import DTypeLike

SPAWN = get_context("spawn")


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


@contextmanager
def try_lock(lock, timeout_s: float = 0):
    """有界持锁，默认立即返回是否成功。由调用点区分丢帧、沿用旧值和超时。"""
    acquired = lock.acquire(timeout=timeout_s) if timeout_s else lock.acquire(False)
    try:
        yield acquired
    finally:
        if acquired:
            lock.release()


class SharedRing:
    """Linux x86_64 上单写多读，以奇偶序列标记保护最新数据副本。"""

    def __init__(self, dtype: DTypeLike, capacity: int):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("ring capacity must be a positive integer")
        self.dtype: np.dtype = np.dtype(dtype)
        self.capacity = capacity
        self._last_snapshot: tuple[dict, int] | None = None
        names = self.dtype.names
        if names is None or self.dtype.hasobject:
            raise ValueError("shared-memory payload requires fields without Python objects")
        self.field_names = frozenset(names)
        self.slot_dtype = np.dtype([("sequence", "<u8"), ("data", self.dtype)], align=True)
        self.buffer = SPAWN.RawArray("b", capacity * self.slot_dtype.itemsize)
        self._sequence = SPAWN.RawValue("Q", 0)

    @property
    def latest_sequence(self) -> int:
        return self._sequence.value

    @property
    def slots(self):
        # 各进程按需构造视图，避免 spawn 序列化 ndarray 时复制共享数据。
        return np.frombuffer(self.buffer, dtype=self.slot_dtype, count=self.capacity)

    def write(self, **fields) -> int:
        if fields.keys() != self.field_names:
            raise ValueError("ring fields do not match the payload dtype")
        sequence = self.latest_sequence + 1
        slot = self.slots[sequence % self.capacity]
        slot["sequence"] = 2 * sequence - 1
        payload = slot["data"]
        for name, value in fields.items():
            payload[name] = value
        slot["sequence"] = 2 * sequence
        self._sequence.value = sequence
        return sequence

    def _copy_slot(self, sequence, names):
        """仅复制所选字段。复制期间槽位被改写时丢弃整份结果。"""
        slot = self.slots[sequence % self.capacity]
        marker = 2 * sequence
        if int(slot["sequence"]) != marker:
            return None
        payload = slot["data"]
        data = {}
        for name in names:
            value = payload[name]
            if isinstance(value, (np.ndarray, np.void)):
                # 保留字段 dtype 的形状。私有 bytes 让缓存无法被改回可写。
                value = np.ndarray(1, dtype=self.dtype[name], buffer=value.tobytes())[0]
            data[name] = value
        return data if int(slot["sequence"]) == marker else None

    def read(self, *, fields=None, minimum_sequence: int = 1) -> tuple[dict, int] | None:
        """返回只读快照和来源序号。复制竞争时只允许回退到仍满足序号和字段要求的缓存。"""
        names = self.field_names if fields is None else frozenset(fields)
        if not names <= self.field_names:
            raise ValueError(f"unknown ring fields: {sorted(names - self.field_names, key=repr)}")
        snapshot = self._last_snapshot
        if snapshot is not None and (snapshot[1] < minimum_sequence or not names <= snapshot[0].keys()):
            snapshot = None
        for _ in range(2):
            sequence = self.latest_sequence
            if not sequence or sequence < minimum_sequence:
                return None
            if snapshot is not None and sequence == snapshot[1]:
                break
            if (data := self._copy_slot(sequence, names)) is not None:
                self._last_snapshot = snapshot = (data, sequence)
                break
        if snapshot is None:
            return None
        data, sequence = snapshot
        if len(names) == len(data):
            return data.copy(), sequence
        return {name: data[name] for name in names}, sequence
