import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from numpy.typing import DTypeLike
from dexmani_real.utils import reject_if, require
from dexmani_real.utils.processes import SPAWN

SAMPLE_HEADER = (("sequence", "<i8"), ("available_ns", "<i8"))

def sample_dtype(payload: np.dtype) -> np.dtype:
    """共享内存与 Raw 共用紧凑布局，去掉设备结构体的对齐填充。"""
    fields = ((name, payload[name]) for name in payload.names or ())
    return np.dtype([*SAMPLE_HEADER, *fields])

@lru_cache
def _field_layout(dtype: np.dtype, fields: tuple[str, ...]) -> tuple[np.dtype, np.dtype]:
    # 读取时保留原偏移，复制时压紧字段，避免取时间戳时复制整幅图像。
    names = [name for name, _ in SAMPLE_HEADER] + list(fields)
    view_dtype = dtype[names]
    packed_dtype = np.dtype([(name, dtype[name]) for name in names])
    return view_dtype, packed_dtype

@contextmanager
def try_lock(lock, timeout_s: float = 0) -> Iterator[bool]:
    # 抢锁失败时由调用方决定丢帧、沿用旧值或报超时。
    acquired = lock.acquire(timeout=timeout_s) if timeout_s else lock.acquire(False)
    try:
        yield acquired
    finally:
        if acquired:
            lock.release()

class SharedMemoryRingBuffer:
    """单写多读环形缓冲，序号从 1 开始。改自 ManiUniCon，适用于 Linux x86_64。"""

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

        # 设备会复用帧，必须在写完载荷后更新可见时间，最后发布序号。
        row["sequence"], row["available_ns"] = seq, time.monotonic_ns()
        self._sequence.value = seq

    def _check_retained(self, start: int, latest: int) -> None:
        # 写端可能已开始覆盖下一槽，但尚未发布新序号。
        if latest - start >= self.capacity - 1:
            raise BufferError(f"sample {start} overwritten (latest {latest})")

    def read_range(self, start: int, stop: int, *, fields: tuple[str, ...] | None = None) -> np.ndarray:
        """按序号读取 [start, stop)，始终保留 sequence 和 available_ns。"""
        latest = self.latest_sequence
        if not 1 <= start <= stop <= latest + 1:
            raise IndexError((start, stop))

        # 先排除已覆盖的区间，避免按积压量分配内存。
        self._check_retained(start, latest)

        # 先将起点折回环内，避免 take 的环绕开销随累计序号增长。
        offset = start % self.capacity
        end = offset + (stop - start)

        if fields is None:
            rows = np.frombuffer(self.buffer, dtype=self.dtype)
            result = rows.take(np.arange(offset, end), mode="wrap")
        else:
            view_dtype, packed_dtype = _field_layout(self.dtype, fields)
            rows = np.frombuffer(self.buffer, dtype=view_dtype)
            if end <= self.capacity:
                result = rows[offset:end].astype(packed_dtype)
            else:
                tail = rows[offset:]
                head = rows[:end - self.capacity]
                result = np.concatenate((tail, head), dtype=packed_dtype)

        # 写端不会等待读端，复制期间也可能发生覆盖。
        self._check_retained(start, self.latest_sequence)
        return result

    def latest_row(self) -> np.void:
        seq = self.latest_sequence
        if not seq:
            raise IndexError((0, 1))

        # 用不可变字节串作为底层存储，关节向量等子数组也只读。
        rows = np.frombuffer(self.buffer, self.dtype)
        snapshot = rows[seq % self.capacity].tobytes()
        self._check_retained(seq, self.latest_sequence)
        return np.frombuffer(snapshot, self.dtype)[0]

    def read_sequence(self, sequence: int, *, fields: tuple[str, ...] | None = None) -> dict:
        sample = self.read_range(sequence, sequence + 1, fields=fields)[0]
        names = self.field_names if fields is None else fields
        values = sample.item()[len(SAMPLE_HEADER):]
        return dict(zip(names, values, strict=True))
