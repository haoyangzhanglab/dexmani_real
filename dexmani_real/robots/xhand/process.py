import time
from collections.abc import Callable
import numpy as np
from dexmani_real.robots import commands
from dexmani_real.robots.xhand.feedback import OVERCURRENT_WARNING_CODE, TACTILE_CHANNELS
from dexmani_real.robots.xhand.protocol import HOLD_COMMANDS, POSITION_COMMANDS, HandChannels
from dexmani_real.robots.xhand.tactile_calibration import unconfirmed_calibration
from dexmani_real.robots.xhand.xhand import CONNECT_TIMEOUT_S, run_hand
from dexmani_real.utils import reject_if, require
from dexmani_real.utils.shared_memory import DeviceProcess, join_worker, wait_owner

STARTUP_TIMEOUT_S, SHUTDOWN_TIMEOUT_S = CONNECT_TIMEOUT_S + 3.0, 1.0
# 原生 SDK 1.4.2 的 close_device() 会等串口读线程，单次等待读取就可能用满 1 秒。
# 另留时间让 owner 发回断开结果并退出，不延长在途命令的取消期限。
SERIAL_DISCONNECT_TIMEOUT_S = 2.0

class XHandProcess(DeviceProcess):
    def __init__(self, cfg, *, motion, tactile_channels=TACTILE_CHANNELS):
        super().__init__(cfg)
        self.channels, self.io = tactile_channels, HandChannels(motion)
        self.busy, self._request_id = False, 0  # 控制线程是唯一请求方。
        self.on_hold: Callable[[commands.HandHold], None] | None = None
        self.last_hold: commands.HandHold | None = None
        self.tactile_metadata: dict[str, dict] = {"tactile_reset": {}, "tactile_calibration": {}}

    @property
    def is_connected(self) -> bool:
        return bool(self.process and self.process.is_alive() and self.io.ready.value and not self.io.closing.value)

    def submission_fits(self, submit_by_ns: int) -> bool:  # 臂发布前，扣除尚未完成的读、发送间隔及一次手部收发的预计用时。
        read_due, now = self.io.read_due_ns.value, time.monotonic_ns()
        earliest = max(now, read_due, self.io.next_send_ns.value)
        return not 0 < read_due <= now and earliest + self.cfg.submission_budget_ns < submit_by_ns

    def check_error(self):
        if not self.process or (self.io.closing.value and not self.io.ready.value):
            return
        if not self.busy and self.pipe.poll():
            self.io.closing.value = True
            self._receive(None)
            raise commands.RobotError("unsolicited XHand reply")
        require(self.process.is_alive() and not self.io.closing.value, "XHand owner unavailable", commands.RobotError)

    def connect(self, *, check_abort) -> np.void:
        deadline = time.monotonic_ns() + round(STARTUP_TIMEOUT_S * 1e9)
        self.launch("xhand-owner", run_hand, self.channels, self.io)
        try:
            self._request("connect", deadline, check_abort)
            initial = self.latest_feedback()  # 首帧可用后才允许后台采样。
            self.io.ready.value = True
            return initial
        except BaseException:
            self.io.closing.value = True
            raise

    def latest_feedback(self) -> np.void:
        self.check_error()
        return self.io.feedback.latest_row()

    def submit(self, attempt: commands.CommandSubmission, check_abort) -> None:
        self._request("stream", attempt.submit_by_ns, check_abort, attempt=attempt)

    def send_home(self, stamp, deadline_ns, check_abort):
        return self._request("home", min(deadline_ns, stamp + self.cfg.feedback_max_age_ns), check_abort, stamp)

    def hold(self, *, deadline_ns: int | None = None, check_abort=None) -> int:
        """返回父进程确认时间。普通停机复用上次有效保持，流式保持独立确认。"""
        self.io.safety.require_ready()
        if deadline_ns is None and self.last_hold and self.last_hold.hand_confirmed_ns is not None:
            self.check_error()
            return self.last_hold.hand_confirmed_ns
        deadline = time.monotonic_ns() + self.cfg.hold_max_age_ns
        if deadline_ns is not None:
            require(check_abort is not None, "stream hold requires cancellation checks")
            deadline = min(deadline, deadline_ns)
        op = "hold" if deadline_ns is None else "stream_hold"
        hold = commands.HandHold(time.monotonic_ns(), deadline)
        self._request(op, deadline, check_abort, attempt=hold)
        assert hold.hand_confirmed_ns is not None
        return hold.hand_confirmed_ns

    def hold_summary(self, *, reused):
        if not (hold := self.last_hold):
            return {"outcome": "not_attempted"}
        code, confirmed = hold.hand_write.return_code if hold.hand_write else None, hold.hand_confirmed_ns
        outcome = "submission_unknown" if hold.hand_write or self.io.closing.value else "rejected_before_write"
        if confirmed:
            outcome = "confirmed_warning" if code else "confirmed"
        status = {"outcome": outcome, "reused": reused and bool(confirmed), "code": code, "confirmed_ns": confirmed}
        status.update(request_id=hold.hand_request_id, attempt_ns=hold.attempt_ns, recovery_reason=self.io.safety.fault)
        return status

    def calibrate_tactile(self, *, check_abort) -> None:
        deadline = time.monotonic_ns() + round(3 * self.cfg.tactile_calibration_timeout_s * 1e9)  # 复位前后检查和复位各留一段。
        self._request("calibrate", deadline, check_abort)

    def _receive(self, expected):
        reply_id, result, error, metadata = self.pipe.recv()
        require(reply_id == expected or (reply_id is None and error), "unexpected XHand reply id", commands.HandCommandUnconfirmed)
        if metadata is not None:
            self.tactile_metadata = metadata
        if error is not None:
            raise error
        return result

    def _abort_request(self, op, exc):
        io, position = self.io, op in POSITION_COMMANDS
        io.cancel.value = True
        io.stop.set()
        # 仅子进程明确确认写入前取消时，普通停机才可继续按实测位置保持。
        if (type(exc) is commands.OperationCancelled and op not in ("connect", "hold")
                and not (io.closing.value or io.emergency.is_set() or (position and io.write.started_ns))):
            return
        if op in HOLD_COMMANDS:
            io.safety.hold_failed.value = True
        if op == "calibrate":
            self.tactile_metadata = unconfirmed_calibration(self.tactile_metadata)
        io.closing.value = True
        if position and isinstance(exc, (OSError, EOFError)):
            raise commands.HandCommandUnconfirmed(f"XHand {op} acknowledgement lost") from exc

    def _await_reply(self, op, deadline, check_abort, attempt, started_ns):
        def service():  # 取消后仍在原截止时间内回收响应，避免迟到回包串入下一请求。
            if check_abort and not self.io.cancel.value:
                try:
                    check_abort()
                except commands.OperationCancelled:
                    self.io.cancel.value = True

        wait_owner(self.pipe.poll, deadline, service, op)
        result = self._receive(self._request_id)
        if op not in POSITION_COMMANDS:
            reject_if(time.monotonic_ns() >= deadline, f"late XHand {op} reply", TimeoutError)
            check_abort()
            return result

        confirmed, write = time.monotonic_ns(), self.io.write
        matched = started_ns <= write.started_ns <= write.reply_ns <= confirmed and write.return_code == result
        require(matched, "missing matching XHand write", commands.HandCommandUnconfirmed)
        if op == "stream":
            attempt.hand_confirmed_ns = confirmed  # 迟到的真实回执也要写进部分提交报告。
            if result == OVERCURRENT_WARNING_CODE and not self.io.safety.warn_only.value:
                raise commands.HandOvercurrent("XHand overcurrent")
        reject_if(confirmed >= deadline, "late XHand confirmation", commands.CommandExpired)
        if op in HOLD_COMMANDS:
            self.io.safety.require_ready()
            attempt.stage, attempt.hand_confirmed_ns = "complete", confirmed
        return result

    def _request(self, op, deadline, check_abort, stamp=None, attempt=None):
        self.check_error()
        require(not self.busy and (op == "connect" or self.is_connected), "XHand unavailable", commands.RobotError)
        if check_abort:
            check_abort()
        io, now = self.io, time.monotonic_ns()
        reject_if(now >= deadline, f"XHand {op} expired", commands.CommandExpired)
        self._request_id += 1
        if op in POSITION_COMMANDS:
            io.write.started_ns = io.write.reply_ns = 0
        if op in HOLD_COMMANDS:
            self.last_hold, io.hold_feedback_ns.value = attempt, 0
            if self.on_hold:
                self.on_hold(attempt)
        if attempt:
            attempt.hand_request_id, stamp = self._request_id, attempt.hand_feedback_ns
        self.busy, io.cancel.value = True, False
        try:
            self.pipe.send((self._request_id, op, deadline, stamp, attempt.hand_target if attempt else None))
            return self._await_reply(op, deadline, check_abort, attempt, now)
        except BaseException as exc:
            self._abort_request(op, exc)
            raise
        finally:
            self.busy = False
            if attempt:
                attempt.hand_write = io.snapshot_write()
            if op in HOLD_COMMANDS and io.hold_feedback_ns.value:
                attempt.hand_target, attempt.hand_feedback_ns = np.frombuffer(io.hold_target).copy(), io.hold_feedback_ns.value
            if op in ("stream", "home") and io.write.started_ns:
                self.last_hold = None

    def disconnect(self):
        self.io.closing.value = True
        timeout = SERIAL_DISCONNECT_TIMEOUT_S if self.cfg.comm_type == "serial" else SHUTDOWN_TIMEOUT_S
        status = join_worker(self.process, timeout, kill_after=SHUTDOWN_TIMEOUT_S)
        try:
            if status is None:
                return
            while self.pipe.poll():
                reply_id, result, error, _ = self.pipe.recv()
                if reply_id is not None:
                    continue
                if error:
                    raise error
                if result == "closed" and status == 0:
                    return
            raise commands.RobotError(f"XHand disconnect unconfirmed, exit={status}")
        finally:
            self.close_handles()
