"""会话持有运行状态，仅停止信号跨进程共享。"""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from enum import Enum
from multiprocessing.synchronize import Event

# 首次关节反馈或控制观测就绪的等待预算。
INITIAL_STATE_TIMEOUT_S = 1.0


class RunEndReason(str, Enum):
    """操作结束意图；异常详情由操作结果保存。"""
    CANCELLED = "cancelled"
    OPERATOR = "operator"
    QUIT = "quit"
    ESTOP = "estop"
    FAILED = "failed"
    DURATION_COMPLETE = "duration_complete"


@dataclass
class MotionAuthority:
    quit_requested: bool = False
    # 取消计数和流程锁仅供父进程线程使用。
    lock: AbstractContextManager = field(default_factory=threading.RLock, repr=False)
    cancel_epoch: int = 1
    stop_signal: Event = field(default_factory=lambda: mp.get_context("spawn").Event(), repr=False)
    emergency_signal: Event = field(default_factory=lambda: mp.get_context("spawn").Event(), repr=False)

    @property
    def estop_request(self) -> bool:
        return self.emergency_signal.is_set()

    @property
    def accepts_operations(self) -> bool:
        """退出或急停后禁止接纳新操作；普通停止期间仍可准备新操作。"""
        return not self.estop_request and not self.quit_requested

    def operation_current(self, epoch: int | None) -> bool:
        """操作未被取消或退出；准备阶段允许 stop 置位，提交时仍须单独检查。"""
        return self.cancel_epoch == epoch and self.accepts_operations

    def request_emergency_stop(self) -> None:
        self.emergency_signal.set()
        self.stop_signal.set()
        # 准备边界可能正在锁内清 stop；急停先锁存，再确保停止信号保留。
        with self.lock:
            self.stop_signal.set()

    def request_stop(self) -> None:
        with self.lock:
            self.cancel_epoch += 1
            self.stop_signal.set()

    def request_quit(self) -> None:
        with self.lock:
            self.quit_requested = True
            self.request_stop()

    @contextmanager
    def cleanup_stage(self, errors: list[tuple[str, BaseException]], stage: str) -> Iterator[None]:
        """收尾中断立即锁存急停；留存原始异常以便继续释放其他资源。"""
        try:
            yield
        except BaseException as exc:  # noqa: BLE001 — 调用方完成资源释放后报告这些错误。
            errors.append((stage, exc))
            if isinstance(exc, KeyboardInterrupt):
                self.request_emergency_stop()


@dataclass
class SessionState:
    motion: MotionAuthority = field(default_factory=MotionAuthority)
    _accepting_discard: bool = field(default=False, init=False, repr=False)
    _discard_requested: bool = field(default=False, init=False, repr=False)

    def begin_trial(self, epoch: int) -> bool:
        """接纳当前操作并开启本段的丢弃意图登记。"""
        with self.motion.lock:
            if not self.motion.operation_current(epoch):
                return False
            self.motion.stop_signal.set()
            self._discard_requested = False
            self._accepting_discard = True
            return True

    def admit_control(self, epoch: int | None) -> int | None:
        """设备准备完成后，在当前代次且未停止时确定控制起点。"""
        with self.motion.lock:
            if self.motion.operation_current(epoch) and not self.motion.stop_signal.is_set():
                return time.monotonic_ns()
            return None

    def request_discard(self) -> None:
        with self.motion.lock:
            if self._accepting_discard:
                self._discard_requested = True
            self.motion.request_stop()

    def freeze_trial(self) -> bool:
        """冻结本段的丢弃意图，供后续收尾读取。"""
        with self.motion.lock:
            self._accepting_discard = False
            return self._discard_requested
