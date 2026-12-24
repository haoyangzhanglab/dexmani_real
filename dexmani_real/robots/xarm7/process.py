import time
from collections.abc import Callable
from multiprocessing.process import BaseProcess

from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.commands import OperationCancelled, RobotError
from dexmani_real.robots.xarm7 import protocol
from dexmani_real.utils import reject_if, require
from dexmani_real.utils.shared_memory import SPAWN, close_worker, join_worker, start_worker, wait_owner

PREPARE_TIMEOUT_NS = round((protocol.READY_TIMEOUT_S + protocol.EXECUTOR_TIMEOUT_S) * 1e9)
EXECUTOR_TIMEOUT_NS = round(protocol.EXECUTOR_TIMEOUT_S * 1e9)


class XArm7Process:
    def __init__(self, cfg, *, motion: MotionAuthority):
        self.motion, self.cfg = motion, cfg
        self.io = protocol.ArmChannels(stop_signal=motion.stop_signal, emergency_signal=motion.emergency_signal)
        self.pipe, self.child_pipe = SPAWN.Pipe()
        self.process: BaseProcess | None = None

    @property
    def physical_stop_confirmed(self) -> bool:
        return self.io.standstill_confirmed(self.cfg)

    def connect(self, *, check_services: Callable[[], None]):
        from dexmani_real.robots.xarm7.controller import run_arm

        reject_if(self.process is not None or self.pipe.closed, "arm process is single-use", RuntimeError)

        epoch, deadline = self.motion.cancel_epoch, time.monotonic_ns() + PREPARE_TIMEOUT_NS

        def check():
            self.check_error()
            check_services()
            if self.io.stop.is_set() or self.io.closing.is_set() or not self.motion.operation_current(epoch):
                raise OperationCancelled("arm startup cancelled")

        check()
        self.process = SPAWN.Process(
            target=run_arm, name="xarm-owner", args=(self.cfg, self.io, self.child_pipe, deadline)
        )
        start_worker(self.process)
        self.child_pipe.close()
        wait_owner(self.io.ready.wait, deadline, check, "arm startup")
        check()
        reject_if(time.monotonic_ns() >= deadline, "arm startup timed out", TimeoutError)

    def check_error(self):
        io = self.io
        for field in (io.fault, io.stop_error, io.disconnect_error):
            if error := field.value:
                raise RobotError(error.decode(errors="replace"))
        if self.process and self.process.exitcode is not None:
            reject_if(self.process.exitcode or not io.closing.is_set(), f"arm exit {self.process.exitcode}", RobotError)
            if io.device_claimed.is_set() and not io.sdk_stop_handled.is_set():
                raise RobotError("owner exited without handling SDK stop")

    def _require_connected(self):
        self.check_error()
        running = self.process and self.process.is_alive()
        require(running and self.io.ready.is_set() and not self.io.closing.is_set(), "arm unavailable", RobotError)

    def snapshot(self):
        self._require_connected()
        return self.io.feedback.latest_row()

    def submit(self, attempt, publish_by):
        self._require_connected()
        return self.io.publish_goal(
            attempt.command, command_id=attempt.command_id, expires_ns=attempt.arm_expires_ns, publish_by_ns=publish_by
        )

    def _request(self, request, cancel_epoch, service):
        io, motion = self.io, self.motion
        deadline = request.deadline_ns
        allowed = motion.operation_current if request.samples is not None else motion.streaming_allowed

        def check():
            service()
            self._require_connected()
            motion.hand_safety.require_ready()
            require(allowed(cancel_epoch), "arm operation cancelled", OperationCancelled)

        self._require_connected()
        io.stop.set()
        limit = min(deadline, time.monotonic_ns() + EXECUTOR_TIMEOUT_NS)
        wait_owner(io.sdk_stop_handled.wait, limit, self._require_connected, "arm SDK stop")
        io.clear_goal(deadline_ns=min(deadline, time.monotonic_ns() + EXECUTOR_TIMEOUT_NS))
        with motion.lock:
            self._require_connected()
            require(motion.operation_current(cancel_epoch), "cancelled before preparation", OperationCancelled)
            motion.hand_safety.require_ready()
            io.stop.clear()
        with motion.stop_on_error():
            check()
            reject_if(time.monotonic_ns() >= deadline, "arm operation expired before submission", TimeoutError)
            self.pipe.send(request)
            try:
                wait_owner(self.pipe.poll, deadline, check, "arm operation")
                error = self.pipe.recv()
            except BaseException as exc:
                # 未回收生命周期回复时结束当前连接，禁止后续操作误用迟到回包。
                io.stop.set()
                io.closing.set()
                if isinstance(exc, OperationCancelled):
                    raise RobotError("in-flight arm request cancelled, reconnect before reuse") from exc
                raise
            self.check_error()
            if error is not None:
                raise error
            check()

    def prepare(self, cancel_epoch, *, service):
        self._request(protocol.ArmRequest(time.monotonic_ns() + PREPARE_TIMEOUT_NS), cancel_epoch, service)

    def home(self, cancel_epoch, *, samples, hand_max_age_s, service, deadline_ns):
        self._request(protocol.ArmRequest(deadline_ns, samples, hand_max_age_s), cancel_epoch, service)

    def wait_physical_stop(self, *, service):
        """SDK 停止成功后仍需连续实测确认。与正在关闭的 owner 共用同一份停稳结果。"""
        io = self.io

        def check():
            self.check_error()
            if service:
                service()

        require(io.stop.is_set(), "stop not requested", OperationCancelled)
        limit = time.monotonic_ns() + EXECUTOR_TIMEOUT_NS
        wait_owner(io.sdk_stop_handled.wait, limit, check, "SDK stop")
        deadline = time.monotonic_ns() + EXECUTOR_TIMEOUT_NS
        while not self.physical_stop_confirmed:
            check()
            reject_if(time.monotonic_ns() >= deadline, "arm standstill unconfirmed", RobotError)
            time.sleep(0.005)

    def close(self):
        self.io.stop.set()
        self.io.closing.set()
        join_worker(self.process, protocol.EXECUTOR_TIMEOUT_S)
        try:
            self.check_error()
            if self.io.device_claimed.is_set() and not self.io.stop_observed_ns.value:
                raise RobotError("arm owner exited without physical stop confirmation")
        finally:
            close_worker(self)
