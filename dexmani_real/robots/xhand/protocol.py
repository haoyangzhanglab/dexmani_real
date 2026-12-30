"""XHand 进程共享的请求类型、采样通道与逐次写入记录。"""

import ctypes
from dexmani_real.configs.real import FEEDBACK_CAPACITY
from dexmani_real.kinematics.robot_model import HAND_DOF
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.commands import HandWrite
from dexmani_real.robots.xhand.feedback import WARNING_DTYPE, hand_state_dtype
from dexmani_real.utils.processes import SPAWN
from dexmani_real.utils.shared_memory import SharedMemoryRingBuffer

HOLD_COMMANDS = ("hold", "stream_hold")
POSITION_COMMANDS = ("stream", "home", *HOLD_COMMANDS)

class SDKWrite(ctypes.Structure):
    """单次 SDK 写。reply_ns 最后发布，0 表示尚无回执。"""

    _fields_ = [
        ("started_ns", ctypes.c_int64),
        ("return_code", ctypes.c_int64),
        ("reply_ns", ctypes.c_int64),
    ]

class HandChannels:
    """SDK 进程发布采样和写入结果，控制进程在同一请求结束前完成快照。"""

    def __init__(self, motion: MotionAuthority, tactile_channels, *, read_only=False):
        self.read_only = read_only
        self.tactile_channels = tactile_channels
        self.stop = motion.stop_signal
        self.emergency = motion.emergency_signal
        self.safety = motion.hand_safety

        self.feedback = SharedMemoryRingBuffer(hand_state_dtype(tactile_channels), capacity=FEEDBACK_CAPACITY)
        self.warnings = SharedMemoryRingBuffer(WARNING_DTYPE, capacity=256)
        self.hold_target = SPAWN.RawArray("d", HAND_DOF)
        self.hold_feedback_ns = SPAWN.RawValue("q", 0)

        # 读写共享 SDK，估计最早发送时间时还要等当前读操作完成。
        self.read_due_ns = SPAWN.RawValue("q", 0)
        self.next_send_ns = SPAWN.RawValue("q", 0)
        self.write = SPAWN.RawValue(SDKWrite)
        self.ready, self.cancel, self.closing = (SPAWN.RawValue("b", False) for _ in range(3))

    def snapshot_write(self) -> HandWrite | None:
        write = self.write
        started_ns = write.started_ns
        if not started_ns:
            return None

        # reply_ns 最后发布，之前的返回码可能仍属于上一次写入。
        reply_ns = write.reply_ns
        return HandWrite(
            started_ns=started_ns,
            reply_ns=reply_ns or None,
            return_code=write.return_code if reply_ns else None,
        )
