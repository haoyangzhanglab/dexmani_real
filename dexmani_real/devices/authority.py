"""父进程的操作授权及设备进程共享的停止信号。"""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from dexmani_real.devices.commands import FeedbackUnavailable, HandOvercurrent
from dexmani_real.utils.ipc import SPAWN


class MotionAuthority:
    def __init__(self, *, termination_requested: Callable[[], bool] | None = None):
        self.termination_requested = termination_requested
        self.quit_requested = False
        # 取消计数和流程锁仅供父进程线程使用。
        self.lock = threading.RLock()
        self.cancel_epoch = 1
        self.stop_signal = SPAWN.Event()
        self.emergency_signal = SPAWN.Event()
        # 父进程按当前操作选择告警处置。切换操作不能解除已经锁存的停止。
        self.hand_overcurrent_warn_only = SPAWN.RawValue("b", False)
        # 仅手部进程写入，记录需要人工恢复的过流停止。
        self.hand_overcurrent_ns = SPAWN.RawValue("q", 0)
        # 父进程核实保持回执，手部进程从失败后重新累计停稳时间。
        self.hand_hold_failed_ns = SPAWN.RawValue("q", 0)

    @property
    def hand_recovery_pending(self) -> bool:
        return bool(self.hand_overcurrent_ns.value or self.hand_hold_failed_ns.value)

    def require_hand_ready(self) -> None:
        if self.hand_overcurrent_ns.value:
            raise HandOvercurrent("hand_overcurrent")
        if self.hand_hold_failed_ns.value:
            raise FeedbackUnavailable("XHand 保持失败，待命时需重新按 B")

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
