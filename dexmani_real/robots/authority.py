import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partialmethod
from dexmani_real.robots.errors import FeedbackUnavailable
from dexmani_real.utils.processes import SPAWN

class HandSafety:
    def __init__(self):
        self.warn_since_ns = SPAWN.RawValue("q", 0)
        self.overcurrent = SPAWN.RawValue("b", False)
        self.hold_failed = SPAWN.RawValue("b", False)

    @property
    def fault(self) -> str | None:
        if self.overcurrent.value:
            return "hand_overcurrent"
        return "hand_hold_failed" if self.hold_failed.value else None

    def require_ready(self) -> None:
        if fault := self.fault:
            raise FeedbackUnavailable(f"{fault}，检查 XHand 并重启会话")

class MotionAuthority:
    def __init__(self, *, termination_requested: Callable[[], bool] | None = None):
        self.termination_requested = termination_requested
        self.quit_requested = False

        # 父进程用 epoch 拒绝取消前的请求，设备进程只观察共享信号。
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
        return not self.estop_request and not self.quit_requested

    def operation_current(self, epoch: int | None) -> bool:
        # 准备阶段允许 stop 置位，流式提交还需检查停止信号。
        return self.cancel_epoch == epoch and self.accepts_operations

    def streaming_allowed(self, epoch: int) -> bool:
        return self.operation_current(epoch) and not self.stop_signal.is_set()

    def poll_termination(self) -> bool:
        if (
            self.termination_requested is None
            or not self.termination_requested()
            or not self.accepts_operations
        ):
            return False
        self.request_quit()
        return True

    def request_emergency_stop(self) -> None:
        self.emergency_signal.set()
        self.stop_signal.set()
        # 准备流程可能正在锁内清除 stop，拿到锁后须再次置位。
        with self.lock:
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
    def stop_on_error(self) -> Iterator[None]:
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
