"""设备与传感器共用的进程启动方式和单写多读缓冲区。"""

import signal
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


class SharedSnapshot:
    """Linux x86_64 单写多读三缓冲。写完后台帧再发布序号，读者只取最新快照。"""

    SLOTS = 3

    def __init__(self, dtype: DTypeLike):
        self.dtype: np.dtype = np.dtype(dtype)
        if self.dtype.names is None or self.dtype.hasobject:
            raise ValueError("shared-memory payload requires fields without Python objects")
        self.field_names = frozenset(self.dtype.names)
        self.buffer = SPAWN.RawArray("b", self.SLOTS * self.dtype.itemsize)
        self._sequence = SPAWN.RawValue("Q", 0)
        self._last_snapshot: tuple[dict, int] | None = None

    @property
    def latest_sequence(self) -> int:
        return self._sequence.value

    def write(self, **fields) -> int:
        # 部分写入会混入上一次使用该槽时的值。
        if fields.keys() != self.field_names:
            raise ValueError("incomplete or unknown shared snapshot fields")
        sequence = self.latest_sequence + 1
        payload = np.frombuffer(self.buffer, dtype=self.dtype)[sequence % self.SLOTS]
        for name, value in fields.items():
            payload[name] = value
        self._sequence.value = sequence
        return sequence

    def read(self, *, fields=None, minimum_sequence: int = 1) -> tuple[dict, int] | None:
        """按需复制。发布与复制重叠时重读一次，只允许回退到字段和序号都符合要求的快照。"""
        names = self.field_names if fields is None else frozenset(fields)
        snapshot = self._last_snapshot
        if snapshot is not None and (snapshot[1] < minimum_sequence or not names <= snapshot[0].keys()):
            snapshot = None
        for _ in range(2):
            sequence = self.latest_sequence
            if not sequence or sequence < minimum_sequence:
                return None
            if snapshot is not None and sequence == snapshot[1]:
                break
            # 在进程内建立视图，避免 spawn 序列化时复制共享区。
            payload = np.frombuffer(self.buffer, dtype=self.dtype)[sequence % self.SLOTS]
            data = {}
            for name in names:
                value = payload[name]
                if isinstance(value, (np.ndarray, np.void)):
                    # 独占的 bytes 保证发布下一帧后，历史与写盘队列仍能共享不可写的旧帧。
                    value = np.frombuffer(value.tobytes(), self.dtype[name])[0]
                else:
                    value = value.item()  # 标量离开共享区即采用 Python 类型，时间差不会发生无符号下溢。
                data[name] = value
            # 三个槽依次用于当前帧、新发布帧和下一次写入。跨两次发布才可能被覆盖。
            if self.latest_sequence - sequence < self.SLOTS - 1:
                self._last_snapshot = snapshot = (data, sequence)
                break
        if snapshot is None:
            return None
        data, sequence = snapshot
        if len(names) == len(data):
            return data.copy(), sequence
        return {name: data[name] for name in names}, sequence
