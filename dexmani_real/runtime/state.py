"""实验会话的操作结束原因和录制意图。"""

import time
from dataclasses import dataclass, field
from enum import Enum

from dexmani_real.robot.authority import MotionAuthority


class RunEndReason(str, Enum):
    """操作结束意图；异常详情由操作结果保存。"""
    CANCELLED = "cancelled"
    OPERATOR = "operator"
    QUIT = "quit"
    ESTOP = "estop"
    FAILED = "failed"
    DURATION_COMPLETE = "duration_complete"


@dataclass
class SessionState:
    motion: MotionAuthority = field(default_factory=MotionAuthority)
    _discard_requested: bool | None = field(default=None, init=False, repr=False)

    def begin_trial(self, epoch: int) -> bool:
        """接纳当前操作并开启本段的丢弃意图登记。"""
        with self.motion.lock:
            if not self.motion.operation_current(epoch):
                return False
            self.motion.stop_signal.set()
            self._discard_requested = False
            return True

    def admit_control(self, epoch: int | None) -> int | None:
        """设备准备完成后，在当前代次且未停止时确定控制起点。"""
        with self.motion.lock:
            if self.motion.operation_current(epoch) and not self.motion.stop_signal.is_set():
                return time.monotonic_ns()
            return None

    def request_discard(self) -> None:
        with self.motion.lock:
            if self._discard_requested is not None:
                self._discard_requested = True
            self.motion.request_stop()

    def freeze_trial(self) -> bool:
        """冻结本段的丢弃意图，供后续收尾读取。"""
        with self.motion.lock:
            discard = self._discard_requested is True
            self._discard_requested = None
            return discard
