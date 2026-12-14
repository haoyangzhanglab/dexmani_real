"""设备与传感器共用的进程启动方式和单写多读缓冲区。"""

import signal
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


class SharedRing:
    """Linux x86_64 上单写多读，以奇偶序列标记保护最新数据副本。

    在线读取只取最新帧。诊断收尾可复制尚未覆盖的窗口，不保证完整历史。"""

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

    def read(self, *, fields=None, minimum_sequence: int = 1) -> tuple[dict, int] | None:
        """返回只读快照和来源序号。复制竞争时只允许回退到仍满足序号和字段要求的缓存。"""
        names = self.field_names if fields is None else frozenset(fields)
        if fields is not None and not names <= self.field_names:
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
            slot = self.slots[sequence % self.capacity]
            marker = 2 * sequence
            if int(slot["sequence"]) != marker:
                continue
            payload = slot["data"]
            data = {}
            for name in names:
                value = payload[name]
                if value.ndim or isinstance(value, np.void):
                    # 结构化标量也可能指向共享槽，须在取出标量前将副本设为只读。
                    array = np.asarray(value).copy()
                    array.flags.writeable = False
                    value = array if array.ndim else array[()]
                data[name] = value
            if marker == int(slot["sequence"]):
                self._last_snapshot = snapshot = (data, sequence)
                break
        if snapshot is None:
            return None
        data, sequence = snapshot
        if len(names) == len(data):
            return data.copy(), sequence
        return {name: data[name] for name in names}, sequence

    def copy_window(self) -> tuple[np.ndarray, int]:
        """按发布顺序复制诊断窗口，返回稳定样本与丢弃数。"""
        last = self.latest_sequence
        sequence = np.arange(max(1, last - self.capacity + 1), last + 1, dtype=np.uint64)
        indices = sequence % self.capacity
        slots = self.slots
        markers = 2 * sequence
        # 两次检查之间用高级索引复制数据，剔除被并发改写的槽。
        valid = slots["sequence"][indices] == markers
        samples = slots["data"][indices]
        valid &= slots["sequence"][indices] == markers
        if not valid.all():
            samples = samples[valid]
        return samples, last - len(samples)
