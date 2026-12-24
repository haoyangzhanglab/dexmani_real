"""XHand 进程共享的请求类型、采样通道与逐次写入记录。"""

import ctypes

import numpy as np

from dexmani_real.configs.real import XHandConfig
from dexmani_real.kinematics.robot_model import HAND_DOF
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.commands import HandWrite
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE, WARNING_DTYPE
from dexmani_real.utils.shared_memory import SPAWN, SharedMemoryRingBuffer
from dexmani_real.utils.timing import sample_is_fresh

HOLD_COMMANDS = ("hold", "stream_hold", "recover")
POSITION_COMMANDS = ("stream", "direct", *HOLD_COMMANDS)


class SDKWrite(ctypes.Structure):
    """单次 SDK 写。reply_ns 最后发布，0 表示尚无回执。"""

    _fields_ = [("started_ns", ctypes.c_int64), ("return_code", ctypes.c_int64), ("reply_ns", ctypes.c_int64)]


class HandChannels:
    """SDK 进程发布采样和写入结果，控制进程在同一请求结束前完成快照。"""

    def __init__(self, cfg: XHandConfig, motion: MotionAuthority, strict_crc: bool):
        self.stop, self.emergency = motion.stop_signal, motion.emergency_signal
        self.safety = motion.hand_safety
        self.strict_crc = strict_crc
        self.stream_gap_ns = SPAWN.RawValue("q", 0)
        self.feedback = SharedMemoryRingBuffer(HAND_STATE_DTYPE)
        self.warnings = SharedMemoryRingBuffer(WARNING_DTYPE, capacity=256)
        self.hold_target = SPAWN.RawArray("d", HAND_DOF)
        self.hold_feedback_ns = SPAWN.RawValue("q", 0)
        self.read_due_ns = SPAWN.RawValue("q", 0)  # 预计读完时间，0 表示当前没有在读。
        self.next_send_ns = SPAWN.RawValue("q", 0)  # 跨请求保留 SDK 发送间隔。
        self.writes = SPAWN.RawArray(SDKWrite, cfg.crc_retries + 1)
        self.last_invalid_read_ns = SPAWN.RawValue(ctypes.c_int64, 0)
        self.ready = SPAWN.RawValue("b", False)  # 父进程先复制首帧，才允许后台采样覆盖它。
        self.cancel = SPAWN.RawValue("b", False)
        self.closing = SPAWN.RawValue("b", False)

    def clear_writes(self) -> None:
        """只有上一条请求已经收尾、下一条尚未发送时可以清空共享槽。"""
        ctypes.memset(self.writes, 0, ctypes.sizeof(self.writes))

    def snapshot_writes(self) -> list[HandWrite]:
        """按调用顺序读取重试。先读发布标记 reply_ns，再取返回码。"""
        writes = []
        for slot in self.writes:
            if not slot.started_ns:
                break
            reply = slot.reply_ns
            writes.append(
                HandWrite(
                    started_ns=slot.started_ns, reply_ns=reply or None, return_code=slot.return_code if reply else None
                )
            )
        return writes


HAND_HOLD_TOLERANCE_RAD = 0.02
HAND_STABLE_SAMPLES = 3
HAND_STANDSTILL_DWELL_NS = 300_000_000


class HandStandstillTracker:
    def __init__(self, config: XHandConfig):
        self.max_age_s = config.feedback_max_age_s
        self._last_ns = 0
        self._anchor_ns = 0
        self._ready_ns = 0
        self.reset()

    def reset(self) -> None:
        self.confirmed_ns = 0
        self.anchor: np.ndarray | None = None
        self.samples = 0

    def observe(self, sample: np.void, *, after_ns: int, observed_ns: int, dwell_from_receipt: bool = False) -> bool:
        stamp = int(sample["timestamp_ns"])
        previous = self._last_ns
        if stamp < previous or not sample_is_fresh(stamp, self.max_age_s, observed_ns):
            self.reset()
            return False
        self._last_ns = stamp
        q = sample["qpos"]
        if stamp <= after_ns or not np.isfinite(q).all():
            self.reset()
            return False
        if self._anchor_ns <= after_ns:
            self.reset()
        if stamp > previous:
            if (
                self.anchor is None
                or not sample_is_fresh(previous, self.max_age_s, stamp)
                or np.max(np.abs(q - self.anchor)) > HAND_HOLD_TOLERANCE_RAD
            ):
                self.anchor = q.copy()
                self._anchor_ns = stamp
                self._ready_ns = (observed_ns if dwell_from_receipt else stamp) + HAND_STANDSTILL_DWELL_NS
                self.samples = 0
            self.samples += 1
        stable = self.samples >= HAND_STABLE_SAMPLES and stamp >= self._ready_ns
        self.confirmed_ns = (self.confirmed_ns or observed_ns) if stable else 0
        return stable
