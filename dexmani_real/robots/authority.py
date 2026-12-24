"""父进程的操作授权及设备进程共享的停止信号。"""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from dexmani_real.robots import commands
from dexmani_real.utils.shared_memory import SPAWN


class HandSafety:
    """父进程和 XHand 进程共享同一份告警策略和故障时间。"""

    def __init__(self):
        self.warn_only = SPAWN.RawValue("b", False)
        self.overcurrent_ns = SPAWN.RawValue("q", 0)  # 仅手部进程写入。
        self.hold_failed_ns = SPAWN.RawValue("q", 0)  # 父进程核实保持回执。

    @property
    def recovery_after_ns(self) -> int:
        return max(self.overcurrent_ns.value, self.hold_failed_ns.value)

    @property
    def fault(self) -> str | None:
        if self.overcurrent_ns.value:
            return "hand_overcurrent"
        return "hand_hold_failed" if self.hold_failed_ns.value else None

    def require_ready(self) -> None:
        reason = self.fault
        if reason == "hand_overcurrent":
            raise commands.HandOvercurrent(reason)
        if reason:
            raise commands.FeedbackUnavailable("XHand 保持失败，待命时需重新按 B")


class MotionAuthority:
    def __init__(self, *, termination_requested: Callable[[], bool] | None = None):
        self.termination_requested = termination_requested
        self.quit_requested = False
        # 取消计数和流程锁仅供父进程线程使用。
        self.lock = threading.RLock()
        self.cancel_epoch = 1
        self.stop_signal = SPAWN.Event()
        self.emergency_signal = SPAWN.Event()
        self.hand_safety = HandSafety()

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

    def streaming_allowed(self, epoch: int) -> bool:
        """与准备和回位不同，流式控制还要求停止信号已解除。"""
        return self.operation_current(epoch) and not self.stop_signal.is_set()

    def poll_termination(self) -> bool:
        """在正常服务点接纳一次外部退出请求，和操作员退出使用同一取消机制。"""
        if self.termination_requested is None or not self.termination_requested() or not self.accepts_operations:
            return False
        self.request_quit()
        return True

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

    def record_error(self, errors: list[tuple[str, BaseException]], stage: str, exc: BaseException) -> None:
        """中断立即锁存急停。同一异常再次传出时保留首次归因。"""
        if any(error is exc for _, error in errors):
            return
        if isinstance(exc, KeyboardInterrupt):
            self.request_emergency_stop()
        errors.append((stage, exc))

    @contextmanager
    def stop_on_error(self) -> Iterator[None]:
        """反馈或提交中断时立即通知设备停止，原异常由调用方处理。"""
        try:
            yield
        except BaseException:
            self.stop_signal.set()
            raise

    @contextmanager
    def cleanup_stage(self, errors: list[tuple[str, BaseException]], stage: str) -> Iterator[None]:
        try:
            yield
        except BaseException as exc:  # noqa: BLE001 — 调用方完成资源释放后报告这些错误。
            self.record_error(errors, stage, exc)
