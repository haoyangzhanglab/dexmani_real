"""父进程提交目标和生命周期请求，SDK 调用由子进程完成。"""

import multiprocessing as mp
import time
from collections.abc import Callable
from multiprocessing.process import BaseProcess

from dexmani_real.ipc.process import start_worker
from dexmani_real.robot.authority import MotionAuthority
from dexmani_real.robot.commands import OperationCancelled, RobotCommand, RobotError
from dexmani_real.robot.xarm7.protocol import (
    EXECUTOR_TIMEOUT_S,
    READY_TIMEOUT_S,
    ArmChannels,
    HomeRequest,
    PhysicalStopRequest,
    PrepareRequest,
)
from dexmani_real.utils.log import raise_cleanup_errors
from dexmani_real.utils.timing import sample_is_fresh

STOP_REPLY_GRACE_S = 0.05


class ArmProcess:
    def __init__(self, cfg, *, motion: MotionAuthority, timing=None):
        self.motion = motion
        self.cfg = cfg
        self.timing = timing
        self.ctx = mp.get_context("spawn")
        self.io = ArmChannels(
            self.ctx,
            stop_signal=motion.stop_signal,
            emergency_signal=motion.emergency_signal,
        )
        self.pipe, self.child_pipe = self.ctx.Pipe()
        self.process: BaseProcess | None = None
        self._reported_errors: set[str] = set()

    @property
    def is_connected(self) -> bool:
        # ready 只表示连接初始化成功；不代表已准备运动。
        return (
            self.process is not None and self.process.is_alive()
            and self.io.ready.is_set() and not self.io.closing.is_set()
        )

    @property
    def is_closed(self) -> bool:
        return self.process is None and self.pipe.closed and self.child_pipe.closed

    @property
    def physical_stop_confirmed(self) -> bool:
        """本次停止周期已有停稳记录；关闭复用该记录时还须核对时效。"""
        return (
            self.io.stop.is_set() and self.io.stop_observed.is_set()
            and not self.io.stop_failed.is_set()
        )

    @property
    def _has_fresh_stop_observation(self) -> bool:
        return self.physical_stop_confirmed and sample_is_fresh(
            self.io.stop_observed_ns.value, self.cfg.feedback_max_age_s, time.monotonic_ns(),
        )

    @property
    def needs_close_stop_confirmation(self) -> bool:
        return self.io.device_claimed.is_set() and not self._has_fresh_stop_observation

    @property
    def stop_reason(self) -> str | None:
        if self.io.stop.is_set():
            return self.io.stop_reason.value.decode() or None
        return None

    def connect(self, *, check_services: Callable[[], None] | None = None):
        from dexmani_real.robot.xarm7.worker import run_arm

        if self.process is not None or self.pipe.closed:
            raise RuntimeError("arm process is single-use")

        cancel_epoch = self.motion.cancel_epoch
        startup_deadline_ns = time.monotonic_ns() + int(
            (READY_TIMEOUT_S + EXECUTOR_TIMEOUT_S) * 1e9
        )

        def check_startup():
            self.check_error()
            if check_services is not None:
                check_services()
            if (self.io.stop.is_set() or self.io.closing.is_set()
                    or not self.motion.operation_current(cancel_epoch)):
                raise OperationCancelled("arm startup cancelled")
            if time.monotonic_ns() >= startup_deadline_ns:
                raise TimeoutError("arm initialization unresolved; owner may still be in SDK")

        check_startup()
        self.process = self.ctx.Process(
            target=run_arm,
            args=(self.cfg, self.io, self.child_pipe, startup_deadline_ns, self.timing),
            name="xarm-owner",
            daemon=False,
        )
        try:
            start_worker(self.process)
            self.child_pipe.close()
            while not self.io.ready.wait(timeout=min(
                0.05, max(0, startup_deadline_ns - time.monotonic_ns()) / 1e9,
            )):
                check_startup()
            check_startup()
        except BaseException as exc:
            self._retire(exc)
            raise

    def _retire(self, error: BaseException) -> None:
        """不能再接纳下一次操作，晚到的设备故障由 close 报告。"""
        if isinstance(error, KeyboardInterrupt):
            self.motion.request_emergency_stop()
        self.io.stop.set()
        self.io.closing.set()

    def _owner_fault(self) -> str | None:
        issue = self.io.fault.value.decode(errors="replace")
        return f"xArm controller fault: {issue}" if issue else None

    def _owner_exit_error(self) -> str | None:
        exitcode = self.process.exitcode if self.process is not None else None
        if exitcode is None:
            return None
        if exitcode != 0 or not self.io.closing.is_set():
            return f"arm owner exited: {exitcode}"
        if self.io.device_claimed.is_set() and not self.io.sdk_stop_handled.is_set():
            return "arm owner exited without handling SDK stop"
        return None

    def _stop_error(self) -> str | None:
        if self.io.stop_failed.is_set():
            return self.io.stop_error.value.decode(errors="replace")
        return None

    def _raise_if_error(self, message: str | None) -> None:
        if message is not None:
            self._reported_errors.add(message)
            raise RobotError(message)

    def check_error(self) -> None:
        self._raise_if_error(self._owner_fault() or self._owner_exit_error() or self._stop_error())

    def _require_connected(self) -> None:
        self.check_error()
        if not self.is_connected:
            raise RobotError("arm owner unavailable")

    def snapshot(self):
        self._require_connected()
        return self.io.read_status(timeout_s=self.cfg.feedback_max_age_s)

    def submit(self, command: RobotCommand, *, expires_ns: int, publish_by_ns: int) -> int:
        self._require_connected()
        return self.io.publish_goal(command, expires_ns=expires_ns, publish_by_ns=publish_by_ns)

    def resume(self, cancel_epoch, *, deadline_ns):
        """旧发布调用已返回；确认停止、清空邮箱后才恢复设备接纳。"""
        self._require_connected()
        self.io.stop.set()
        self._wait_for_stop_event(
            self.io.sdk_stop_handled, "arm SDK stop",
            deadline_ns=min(time.monotonic_ns() + int(EXECUTOR_TIMEOUT_S * 1e9), deadline_ns),
        )
        self.io.clear_goal(deadline_ns=min(deadline_ns, time.monotonic_ns() + int(EXECUTOR_TIMEOUT_S * 1e9)))
        with self.motion.lock:
            self.check_error()
            if not self.motion.operation_current(cancel_epoch) or self.io.closing.is_set():
                raise OperationCancelled("operation cancelled before preparation")
            if time.monotonic_ns() >= deadline_ns:
                raise TimeoutError("arm operation deadline expired before preparation")
            # Owner 接纳请求时清除上一停止周期的确认。
            self.io.stop.clear()

    def request_operation(self, request: PrepareRequest | HomeRequest, *, service, cancel_epoch):
        """普通取消确认停止并消费回复后抛出；其他失败关闭 owner。"""
        deadline_ns = request.deadline_ns
        reply_pending = False

        def check_cancelled():
            # HOME 成功后 owner 主动置 stop，流式准备成功后则必须仍可接收目标。
            if not self.motion.operation_current(cancel_epoch) or (
                isinstance(request, PrepareRequest) and self.io.stop.is_set()
            ):
                raise OperationCancelled("arm operation cancelled")

        try:
            self.resume(cancel_epoch, deadline_ns=deadline_ns)
            service()
            check_cancelled()
            if time.monotonic_ns() >= deadline_ns:
                raise TimeoutError("arm operation deadline expired before submission")
            self.pipe.send(request)
            reply_pending = True
            while not self.pipe.poll(0.005):
                service()
                check_cancelled()
                if time.monotonic_ns() >= deadline_ns or not self.is_connected:
                    raise TimeoutError("arm operation unresolved before deadline")
            error = self.pipe.recv()
            reply_pending = False
            if error is not None:
                if isinstance(error, Exception):
                    self.check_error()
                raise error
            self.check_error()
            check_cancelled()
        except BaseException as failure:
            if (not isinstance(failure, OperationCancelled)
                    or self.io.emergency.is_set() or self.io.closing.is_set()):
                self._retire(failure)
                raise
            self.io.stop.set()
            try:
                self._finish_cancellation(service, reply_pending)
            except BaseException as cleanup:
                self._retire(cleanup)
                raise
            raise

    def _finish_cancellation(self, service, reply_pending: bool) -> None:
        """同一预算内等到 SDK 停止并取走本次回复，防止下一次操作读到旧回复。"""
        deadline = time.monotonic() + EXECUTOR_TIMEOUT_S
        while True:
            service()
            self._require_connected()
            if self.io.emergency.is_set():
                raise OperationCancelled("arm emergency stop during cancellation")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("arm cancellation unresolved: stop or lifecycle reply missing")
            wait_s = min(0.005, remaining)
            if reply_pending:
                if self.pipe.poll(wait_s):
                    error = self.pipe.recv()
                    if error is not None and not isinstance(error, OperationCancelled):
                        raise error
                    reply_pending = False
            elif self.io.sdk_stop_handled.is_set():
                return
            else:
                self.io.sdk_stop_handled.wait(wait_s)

    def prepare(self, cancel_epoch, *, service):
        self.request_operation(
            PrepareRequest(
                time.monotonic_ns() + int((READY_TIMEOUT_S + EXECUTOR_TIMEOUT_S) * 1e9),
            ),
            service=service,
            cancel_epoch=cancel_epoch,
        )

    def publish_home_hand_stamp(self, stamp):
        value = self.io.home_hand_stamp
        if not value.get_lock().acquire(timeout=self.cfg.feedback_max_age_s):
            raise TimeoutError("HOME hand timestamp lock unavailable")
        try:
            value.get_obj().value = stamp
        finally:
            value.get_lock().release()

    def home(self, cancel_epoch, *, samples, hand_max_age_s, service, deadline_ns):
        self.request_operation(
            HomeRequest(deadline_ns, samples, hand_max_age_s),
            service=service,
            cancel_epoch=cancel_epoch,
        )

    def _wait_for_stop_event(self, event, stage, *, deadline_ns, service=None) -> None:
        while not event.is_set():
            if self.process is None or not self.process.is_alive():
                if event.is_set():
                    break  # Owner 可能在检查期间发布结果并退出。
                raise RobotError(f"{stage} unresolved: arm owner exited before reporting")
            if service is not None:
                service()
            remaining_ns = deadline_ns - time.monotonic_ns()
            if remaining_ns <= 0:
                raise TimeoutError(f"{stage} unresolved: owner reply timed out")
            event.wait(min(0.005 if service is not None else 0.05, remaining_ns / 1e9))
        self._raise_if_error(self._stop_error())

    def wait_physical_stop(self, *, service=None) -> None:
        """等待 SDK 停止和实测停稳，独立于此前的运动故障。"""
        if not self.io.stop.is_set():
            raise OperationCancelled("arm stop was not requested")
        self._wait_for_stop_event(
            self.io.sdk_stop_handled, "arm SDK stop",
            deadline_ns=time.monotonic_ns() + int(EXECUTOR_TIMEOUT_S * 1e9),
        )

        deadline_ns = time.monotonic_ns() + int(EXECUTOR_TIMEOUT_S * 1e9)
        # Owner 到达采样期限后仍需发送失败回复。
        reply_deadline_ns = deadline_ns + round(STOP_REPLY_GRACE_S * 1e9)
        if self.is_connected and not self.io.fault.value:
            try:
                self.pipe.send(PhysicalStopRequest(deadline_ns))
                while not self.pipe.poll(0.005):
                    if not self.is_connected or self.io.fault.value:
                        break
                    if service is not None:
                        service()
                    if time.monotonic_ns() >= reply_deadline_ns:
                        raise TimeoutError("arm physical stop unresolved: owner reply timed out")
                else:
                    self.pipe.recv()
            except (BrokenPipeError, EOFError):
                self.io.closing.set()
            except BaseException as exc:
                self._retire(exc)
                raise
        self._wait_for_stop_event(
            self.io.stop_observed, "arm physical stop", deadline_ns=reply_deadline_ns, service=service,
        )
        if not self._has_fresh_stop_observation:
            raise RobotError("arm physical stop unconfirmed: observation unavailable or stale")

    def close(self) -> None:
        """回收 Owner 和管道，物理停稳确认须在关闭反馈通道前完成。"""
        self.io.stop.set()
        self.io.closing.set()
        errors: list[tuple[str, BaseException]] = []
        if self.process is not None and self.process.pid is not None:
            with self.motion.cleanup_stage(errors, "join"):
                self.process.join(EXECUTOR_TIMEOUT_S)
        # join 后报告晚到的故障和断开错误，已经传播的故障由其调用者保留。
        fault = self._owner_fault()
        if fault is not None and fault not in self._reported_errors:
            errors.insert(0, ("owner", RobotError(fault)))
        stop_error = self._stop_error()
        if stop_error is not None and stop_error not in self._reported_errors:
            errors.append(("stop", RobotError(stop_error)))
        disconnect_error = self.io.disconnect_error.value.decode(errors="replace")
        if disconnect_error:
            errors.append(("disconnect", RobotError(f"xArm disconnect failed: {disconnect_error}")))
        if self.process is not None and self.process.is_alive():
            errors.append(("join", TimeoutError("arm owner process still active; stop/disconnect unresolved")))
        else:
            exit_error = self._owner_exit_error()
            if exit_error is not None and exit_error not in self._reported_errors:
                # 有故障详情时退出码只作补充。否则进程异常退出是首要错误。
                if fault is None:
                    errors.insert(0, ("exit", RobotError(exit_error)))
                else:
                    errors.append(("exit", RobotError(exit_error)))
            # join 只等待退出。读完退出码后释放进程句柄和两端管道。
            if self.process is not None:
                with self.motion.cleanup_stage(errors, "process_close"):
                    self.process.close()
                    self.process = None
            for pipe in (self.child_pipe, self.pipe):
                with self.motion.cleanup_stage(errors, "pipe"):
                    pipe.close()
        raise_cleanup_errors("arm", errors)
