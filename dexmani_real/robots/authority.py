import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partialmethod
from dexmani_real.robots import commands
from dexmani_real.utils import reject_if
from dexmani_real.utils.shared_memory import SPAWN

class HandSafety:
    def __init__(self):
        # 过流由手部进程锁存，保持失败由父进程确认。
        self.warn_only, self.overcurrent, self.hold_failed = (SPAWN.RawValue("b", False) for _ in range(3))

    @property
    def fault(self) -> str | None:
        if self.overcurrent.value:
            return "hand_overcurrent"
        return "hand_hold_failed" if self.hold_failed.value else None

    def require_ready(self) -> None:
        reason = self.fault
        reject_if(reason == "hand_overcurrent", reason, commands.HandOvercurrent)
        reject_if(reason, "XHand 保持失败，检查设备并重启会话", commands.FeedbackUnavailable)

class MotionAuthority:
    def __init__(self, *, termination_requested: Callable[[], bool] | None = None):
        self.termination_requested, self.quit_requested = termination_requested, False
        self.lock, self.cancel_epoch = threading.RLock(), 1  # 取消计数和流程锁仅供父进程线程使用。
        self.stop_signal, self.emergency_signal = SPAWN.Event(), SPAWN.Event()
        self.hand_safety = HandSafety()

    @property
    def estop_request(self) -> bool:
        return self.emergency_signal.is_set()

    @property
    def accepts_operations(self) -> bool:
        return not self.estop_request and not self.quit_requested

    def operation_current(self, epoch: int | None) -> bool:  # 操作未被取消或退出；准备阶段允许 stop 置位，提交时仍须单独检查。
        return self.cancel_epoch == epoch and self.accepts_operations

    def streaming_allowed(self, epoch: int) -> bool:
        return self.operation_current(epoch) and not self.stop_signal.is_set()

    def poll_termination(self) -> bool:
        if self.termination_requested is None or not self.termination_requested() or not self.accepts_operations:
            return False
        self.request_quit()
        return True

    def request_emergency_stop(self) -> None:
        self.emergency_signal.set()
        self.stop_signal.set()
        with self.lock:  # 准备边界可能正在锁内清 stop；急停先锁存，再确保停止信号保留。
            self.stop_signal.set()

    def request_stop(self, *, quit_session=False) -> None:
        with self.lock:
            self.quit_requested |= quit_session
            self.cancel_epoch += 1
            self.stop_signal.set()

    request_quit = partialmethod(request_stop, quit_session=True)

    def record_error(self, errors: list[tuple[str, BaseException]], stage: str, exc: BaseException) -> None:
        """中断立即锁存急停。同一异常再次传出时保留首次归因。"""
        if any(error is exc for _, error in errors):
            return
        if isinstance(exc, KeyboardInterrupt):
            self.request_emergency_stop()
        errors.append((stage, exc))

    @contextmanager
    def stop_on_error(self) -> Iterator[None]:  # 反馈或提交中断时立即通知设备停止，原异常由调用方处理。
        try:
            yield
        except BaseException:
            self.stop_signal.set()
            raise

    def cleanup(self, errors, stage, action, *args, retry_interrupt=False, **kwargs):
        """独立执行清理步骤。仅幂等的收尾任务可在 Ctrl+C 后恢复等待。"""
        while True:
            try:
                return action(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001
                self.record_error(errors, stage, exc)
                if not retry_interrupt or not isinstance(exc, KeyboardInterrupt):
                    return None
