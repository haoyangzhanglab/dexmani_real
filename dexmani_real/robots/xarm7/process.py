import time
from collections.abc import Callable
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.errors import OperationCancelled, RobotError
from dexmani_real.robots.xarm7 import protocol
from dexmani_real.utils import SERVICE_POLL_S, reject_if, require
from dexmani_real.utils.processes import DeviceProcess, join_worker, wait_owner

PREPARE_TIMEOUT_NS = round((protocol.READY_TIMEOUT_S + protocol.EXECUTOR_TIMEOUT_S) * 1e9)
EXECUTOR_TIMEOUT_NS = round(protocol.EXECUTOR_TIMEOUT_S * 1e9)

class XArm7Process(DeviceProcess):
    def __init__(self, cfg, eef_bounds_m, *, motion: MotionAuthority):
        super().__init__(cfg)
        self.motion = motion
        self.eef_bounds_m = eef_bounds_m
        self.io = protocol.ArmChannels(motion)

    def connect(self, *, check_abort: Callable[[], None]):
        # 控制器依赖 Ruckig，离线读取设备记录时无需加载。
        from dexmani_real.robots.xarm7.controller import run_arm

        deadline_ns = time.monotonic_ns() + PREPARE_TIMEOUT_NS
        check_abort()
        self.launch("xarm-owner", run_arm, self.io, self.eef_bounds_m, deadline_ns)
        wait_owner(self.io.ready.wait, deadline_ns, check_abort, "arm startup")
        check_abort()
        reject_if(time.monotonic_ns() >= deadline_ns, "arm startup timed out", TimeoutError)

    def check_error(self):
        io = self.io
        for field in (io.fault, io.stop_error, io.disconnect_error):
            if error := field.value:
                raise RobotError(error.decode(errors="replace"))
        if self.process and (exitcode := self.process.exitcode) is not None:
            reject_if(exitcode or not io.closing.is_set(), f"arm exit {exitcode}", RobotError)
            reject_if(
                io.device_claimed.is_set() and not io.sdk_stop_handled.is_set(),
                "owner exited without SDK stop",
                RobotError,
            )

    def _require_connected(self):
        self.check_error()
        require(
            self.process and self.io.ready.is_set() and not self.io.closing.is_set(),
            "arm unavailable", RobotError,
        )

    def snapshot(self):
        self._require_connected()
        return self.io.feedback.latest_row()

    def submit(self, attempt, publish_by):
        self._require_connected()
        return self.io.publish_goal(attempt, publish_by)

    def prepare(self, cancel_epoch, *, service, home: protocol.ArmRequest | None = None):
        request = home or protocol.ArmRequest(time.monotonic_ns() + PREPARE_TIMEOUT_NS)
        io, motion = self.io, self.motion
        deadline_ns = request.deadline_ns

        def check(*, stopping=False):
            service()
            self._require_connected()
            motion.hand_safety.require_ready()
            allowed = motion.operation_current if stopping or home is not None else motion.streaming_allowed
            require(allowed(cancel_epoch), "arm operation cancelled", OperationCancelled)

        self._require_connected()
        io.stop.set()
        self.wait_physical_stop(service=lambda: check(stopping=True), deadline_ns=deadline_ns)
        io.clear_goal(deadline_ns=min(deadline_ns, time.monotonic_ns() + EXECUTOR_TIMEOUT_NS))

        # 与 request_stop 互斥，不能清掉新一轮取消信号。
        with motion.lock:
            self._require_connected()
            require(motion.operation_current(cancel_epoch), "cancelled before preparation", OperationCancelled)
            motion.hand_safety.require_ready()
            require(
                io.standstill_confirmed(self.cfg),
                "arm lost standstill before preparation", OperationCancelled,
            )
            io.stop.clear()

        with motion.stop_on_error():
            check()
            reject_if(
                time.monotonic_ns() >= deadline_ns,
                "arm operation expired before submission", TimeoutError,
            )
            self.pipe.send(request)
            try:
                wait_owner(self.pipe.poll, deadline_ns, check, "arm operation")
                error = self.pipe.recv()
            except BaseException as exc:
                # 回执未收回时结束连接，避免下次请求误用迟到回包。
                io.stop.set()
                io.closing.set()
                if isinstance(exc, OperationCancelled):
                    raise RobotError("in-flight arm request cancelled, reconnect before reuse") from exc
                raise

            self.check_error()
            if error is not None:
                raise error
            check()

    def wait_physical_stop(self, *, service, deadline_ns=None):
        """SDK 停止成功后仍需连续实测确认。与正在关闭的 owner 共用同一份停稳结果。"""
        io = self.io

        def stage_deadline():
            end_ns = time.monotonic_ns() + EXECUTOR_TIMEOUT_NS
            return end_ns if deadline_ns is None else min(end_ns, deadline_ns)

        def check():
            self.check_error()
            self.motion.poll_termination()
            if service:
                service()

        require(io.stop.is_set(), "stop not requested", OperationCancelled)
        stop_by_ns = stage_deadline()
        wait_owner(io.sdk_stop_handled.wait, stop_by_ns, check, "SDK stop")
        check()
        reject_if(time.monotonic_ns() >= stop_by_ns, "arm SDK stop timed out", RobotError)

        settled_by_ns = stage_deadline()
        while not io.standstill_confirmed(self.cfg):
            check()
            reject_if(time.monotonic_ns() >= settled_by_ns, "arm standstill unconfirmed", RobotError)
            time.sleep(SERVICE_POLL_S)

    def close(self):
        self.io.stop.set()
        self.io.closing.set()
        join_worker(self.process, protocol.EXECUTOR_TIMEOUT_S)
        try:
            self.check_error()
            reject_if(
                self.io.device_claimed.is_set() and not self.io.stop_observed_ns.value,
                "arm stop unconfirmed",
                RobotError,
            )
        finally:
            self.close_handles()
