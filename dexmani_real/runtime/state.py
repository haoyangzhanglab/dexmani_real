"""实验会话的操作结束原因和录制意图。"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from dexmani_real.robot.authority import MotionAuthority

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from dexmani_real.data.recorder import EpisodeRecorder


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
    discard_requested: bool = field(default=False, init=False)
    _accept_discard: bool = field(default=False, init=False)

    def begin_trial(self, epoch: int) -> bool:
        """接纳当前操作并开启本段的丢弃意图登记。"""
        with self.motion.lock:
            if not self.motion.operation_current(epoch):
                return False
            self.motion.stop_signal.set()
            self.discard_requested = False
            self._accept_discard = True
            return True

    def admit_control(self, epoch: int | None) -> int | None:
        """设备准备完成后，在当前代次且未停止时确定控制起点。"""
        with self.motion.lock:
            if self.motion.operation_current(epoch) and not self.motion.stop_signal.is_set():
                return time.monotonic_ns()
            return None

    def request_discard(self) -> None:
        with self.motion.lock:
            if self._accept_discard:
                self.discard_requested = True
            self.motion.request_stop()

    @contextmanager
    def control_tick(
        self, append_row: Callable[[], None], errors: list[tuple[str, BaseException]],
    ) -> Iterator[None]:
        """控制失败先锁存停止。应用仍可录下已提交的动作，追加失败保留为次因。"""
        try:
            yield
        except BaseException as primary:
            motion = self.motion
            if isinstance(primary, KeyboardInterrupt):
                motion.request_emergency_stop()
            else:
                motion.stop_signal.set()
            with motion.cleanup_stage(errors, "recording_append", primary=primary):
                append_row()
            raise
        append_row()

    def finish_while_stopped(
        self, recorder: EpisodeRecorder | None, reason: str | None, *,
        poll_operator: Callable[[], object], service_feedback: Callable[[], None],
    ) -> bool:
        """段间继续服务输入和设备。退出时将剩余文件处置交给会话关闭。"""
        motion = self.motion
        while motion.accepts_operations:
            poll_operator()
            if not motion.accepts_operations:
                break
            service_feedback()
            if not motion.accepts_operations:
                break
            if self.finish_recording(recorder, reason, wait=False):
                return True
            time.sleep(0.005)
        return False

    def finish_recording(
        self, recorder: EpisodeRecorder | None, reason: str | None, *,
        wait: bool = True, on_interrupt: Callable[[KeyboardInterrupt], None] | None = None,
    ) -> bool:
        """首次处置时冻结 D 键意图。后续轮询和最终关闭沿用同一决定。"""
        with self.motion.lock:
            self._accept_discard = False
            save = not self.discard_requested
        if recorder is None:
            return True
        result = recorder.finish(save=save, reason=reason, wait=wait, on_interrupt=on_interrupt)
        if result is None:
            return False
        if result.error is not None:
            raise result.error
        return True
