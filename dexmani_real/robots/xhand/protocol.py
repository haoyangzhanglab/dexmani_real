"""XHand 进程共享的请求类型、采样通道与逐次写入记录。"""

import ctypes

import numpy as np

from dexmani_real.configs.real import XHandConfig
from dexmani_real.kinematics.robot_model import HAND_DOF
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.commands import HandWrite
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE, WARNING_DTYPE
from dexmani_real.utils import sample_is_fresh
from dexmani_real.utils.shared_memory import SPAWN, SharedMemoryRingBuffer

HOLD_COMMANDS = ("hold", "stream_hold")
POSITION_COMMANDS = ("stream", "direct", *HOLD_COMMANDS)


class SDKWrite(ctypes.Structure):
    """单次 SDK 写。reply_ns 最后发布，0 表示尚无回执。"""

    _fields_ = [("started_ns", ctypes.c_int64), ("return_code", ctypes.c_int64), ("reply_ns", ctypes.c_int64)]


class HandChannels:
    """SDK 进程发布采样和写入结果，控制进程在同一请求结束前完成快照。"""

    def __init__(self, motion: MotionAuthority):
        self.stop, self.emergency = motion.stop_signal, motion.emergency_signal
        self.safety = motion.hand_safety
        self.feedback = SharedMemoryRingBuffer(HAND_STATE_DTYPE)
        self.warnings = SharedMemoryRingBuffer(WARNING_DTYPE, capacity=256)
        self.hold_target, self.hold_feedback_ns = SPAWN.RawArray("d", HAND_DOF), SPAWN.RawValue("q", 0)
        self.read_due_ns = SPAWN.RawValue("q", 0)  # 预计读完时间，0 表示当前没有在读。
        self.next_send_ns = SPAWN.RawValue("q", 0)  # 跨请求保留 SDK 发送间隔。
        self.write = SPAWN.RawValue(SDKWrite)
        self.ready = SPAWN.RawValue("b", False)  # 父进程先复制首帧，才允许后台采样覆盖它。
        self.cancel, self.closing = SPAWN.RawValue("b", False), SPAWN.RawValue("b", False)

    def snapshot_write(self) -> HandWrite | None:
        write = self.write
        if not write.started_ns:
            return None
        # reply_ns 最后发布，0 时即使已经返回也不能读取未确认的返回码。
        reply = write.reply_ns
        code = write.return_code if reply else None
        return HandWrite(started_ns=write.started_ns, reply_ns=reply or None, return_code=code)


HAND_HOLD_TOLERANCE_RAD = 0.02
HAND_STABLE_SAMPLES = 3
HAND_STANDSTILL_DWELL_NS = 300_000_000


class HandStandstillTracker:
    def __init__(self, config: XHandConfig, after_ns: int):
        self.after_ns = after_ns
        self.max_age_s = config.feedback_max_age_s
        self._last_ns = self._ready_ns = 0
        self.reset()

    def reset(self) -> None:
        self.anchor: np.ndarray | None = None
        self.samples = 0

    def observe(self, sample: np.void, *, observed_ns: int, dwell_from_receipt: bool = False) -> bool:
        stamp, previous = int(sample["timestamp_ns"]), self._last_ns
        if stamp < previous or not sample_is_fresh(stamp, self.max_age_s, observed_ns):
            self.reset()
            return False
        self._last_ns = stamp
        q = sample["qpos"]
        if stamp <= self.after_ns or not np.isfinite(q).all():
            self.reset()
            return False
        if stamp > previous:
            continuous = sample_is_fresh(previous, self.max_age_s, stamp)
            if not continuous or self.anchor is None or np.max(np.abs(q - self.anchor)) > HAND_HOLD_TOLERANCE_RAD:
                self.anchor = q.copy()
                self._ready_ns = (observed_ns if dwell_from_receipt else stamp) + HAND_STANDSTILL_DWELL_NS
                self.samples = 0
            self.samples += 1
        return self.samples >= HAND_STABLE_SAMPLES and stamp >= self._ready_ns
