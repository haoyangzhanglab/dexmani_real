import time
from contextlib import contextmanager
import numpy as np
from numpy.typing import DTypeLike
from dexmani_real.utils import reject_if, require
from dexmani_real.utils.processes import SPAWN

SAMPLE_HEADER = (("sequence", "<i8"), ("available_ns", "<i8"))

def sample_dtype(payload: np.dtype) -> np.dtype:
    """共享内存和 Raw 都按字段顺序紧密存储，不带设备结构体的对齐填充。"""
    return np.dtype([*SAMPLE_HEADER, *((key, payload[key]) for key in payload.names or ())])

@contextmanager
def try_lock(lock, timeout_s: float = 0):
    # 抢锁失败时由调用方决定丢帧、沿用旧值或报超时。
    acquired = lock.acquire(timeout=timeout_s) if timeout_s else lock.acquire(False)
    try:
        yield acquired
    finally:
        if acquired:
            lock.release()

class SharedMemoryRingBuffer:
    """改自 ManiUniCon 的单写多读环形缓冲，适用于 Linux x86_64。

    序号从 1 开始。写端不等待读端，读端复制后复核覆盖。
    """

    def __init__(self, dtype: DTypeLike, capacity: int = 64):
        payload: np.dtype = np.dtype(dtype)
        reject_if(capacity < 2, "capacity must allow a published sample and a writing slot")
        if not payload.names or payload.hasobject:
            raise ValueError("shared samples require named fields without Python objects")

        self.field_names = payload.names
        self.capacity = capacity
        self._keys = frozenset(self.field_names)
        self.dtype = sample_dtype(payload)
        self.buffer = SPAWN.RawArray("b", capacity * self.dtype.itemsize)
        self._sequence = SPAWN.RawValue("Q", 0)

    @property
    def latest_sequence(self) -> int:
        return self._sequence.value

    def write(self, sample: np.void | None = None, /, **fields) -> None:
        seq = self.latest_sequence + 1
        rows = np.frombuffer(self.buffer, dtype=self.dtype)
        slot = seq % self.capacity
        row = rows[slot]

        if sample is None:
            require(fields.keys() == self._keys, "incomplete shared sample")
            for name, value in fields.items():
                row[name] = value
        else:
            require(not fields and sample.dtype == self.dtype, "incompatible shared sample")
            rows[slot] = sample

        # 设备复用本地帧，序号和可见时间始终由发布端填写。
        row["sequence"], row["available_ns"] = seq, time.monotonic_ns()
        self._sequence.value = seq

    def _check_retained(self, start: int, latest: int) -> None:
        # 下一个槽可能正在写入，发布序号尚未推进，不能把它当成可读的最老样本。
        reject_if(
            latest - start >= self.capacity - 1,
            f"sample {start} overwritten (latest {latest})",
            BufferError,
        )

    def read_range(self, start: int, stop: int, *, fields=None) -> np.ndarray:
        """读取 [start, stop) 的独立快照。可只取时钟，避免在控制线程复制整段图像。"""
        latest = self.latest_sequence
        reject_if(start < 1 or stop > latest + 1 or stop < start, (start, stop), IndexError)
        # 先拒绝已覆盖的区间，避免按积压量分配内存。
        self._check_retained(start, latest)

        # 先折回环内，避免 take 的 wrap 开销随累计序号增长。
        first = start % self.capacity
        end = first + (stop - start)
        rows = np.frombuffer(self.buffer, dtype=self.dtype)
        if fields is None:
            result = rows.take(np.arange(first, end), mode="wrap")
        else:
            # 多字段视图仍有原行的间隙，按紧凑布局复制才能跳过未请求的图像。
            names = ["sequence", "available_ns", *fields]
            packed = np.dtype([(key, self.dtype[key]) for key in names])
            selected = rows[names]
            if end <= self.capacity:
                result = selected[first:end].astype(packed)
            else:
                result = np.concatenate((selected[first:], selected[:end - self.capacity]), dtype=packed)

        # 复制期间写端不会等待，返回前要再次确认样本尚未被覆盖。
        self._check_retained(start, self.latest_sequence)
        return result

    def latest_row(self) -> np.void:
        seq = self.latest_sequence  # 设备 connect 在发布首帧后才返回。
        rows = self.read_range(seq, seq + 1)
        rows.flags.writeable = False
        return rows[0]

    def read_sequence(self, sequence: int, *, fields=None) -> dict:
        sample = self.read_range(sequence, sequence + 1, fields=fields)[0]
        names = self.field_names if fields is None else fields
        values = sample.item()[len(SAMPLE_HEADER):]
        return dict(zip(names, values, strict=True))
