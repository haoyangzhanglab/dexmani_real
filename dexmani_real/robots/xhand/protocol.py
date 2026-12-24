"""XHand 进程共享的请求类型、采样通道与逐次写入记录。"""

import ctypes

from dexmani_real.configs.devices.xhand import XHandConfig
from dexmani_real.kinematics.robot_model import HAND_DOF
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.commands import HandWrite
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE, WARNING_DTYPE
from dexmani_real.utils.shared_memory import SPAWN, SharedMemoryRingBuffer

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

    def snapshot_writes(self, destination: list[HandWrite] | None) -> HandWrite | None:
        """按调用顺序保留每次重试。未发布 reply_ns 时，返回码还不可信。"""
        last = None
        for slot in self.writes:
            started = slot.started_ns
            if not started:
                break
            reply = slot.reply_ns
            last = HandWrite(
                started_ns=started, reply_ns=reply or None, return_code=slot.return_code if reply else None
            )
            if destination is not None:
                destination.append(last)
        return last
