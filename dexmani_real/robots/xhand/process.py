import time
from collections.abc import Callable
import numpy as np
from dexmani_real.robots import commands
from dexmani_real.robots.errors import CommandExpired, HandCommandUnconfirmed, OperationCancelled, RobotError
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.robots.xhand.protocol import HOLD_COMMANDS, POSITION_COMMANDS, HandChannels
from dexmani_real.robots.xhand.tactile_calibration import unconfirmed_calibration
from dexmani_real.robots.xhand.xhand import CONNECT_TIMEOUT_S, run_hand
from dexmani_real.utils import reject_if, require
from dexmani_real.utils.processes import DeviceProcess, join_worker, wait_owner

STARTUP_TIMEOUT_S, SHUTDOWN_TIMEOUT_S = CONNECT_TIMEOUT_S + 3.0, 1.0
# SDK 1.4.2 关闭串口时可能等读线程 1 秒，断开回执和退出还需要余量。
SERIAL_DISCONNECT_TIMEOUT_S = 2.0

class XHandProcess(DeviceProcess):
    def __init__(self, cfg, *, motion, tactile_channels=TACTILE_CHANNELS):
        super().__init__(cfg)
        self.channels = tactile_channels
        self.io = HandChannels(motion)
        self.busy = False  # 只有控制线程发请求，无需跨线程争抢。
        self._request_id = 0

        self.on_hold: Callable[[commands.HandHold], None] | None = None
        self.last_hold: commands.HandHold | None = None
        self.tactile_metadata: dict[str, dict]

    @property
    def is_connected(self) -> bool:
        return bool(
            self.process
            and self.process.is_alive()
            and self.io.ready.value
            and not self.io.closing.value
        )

    def submission_fits(self, submit_by_ns: int) -> bool:
        # 读和写共用一个设备进程。读已超期时无法预测下一次写入时间。
        read_due_ns = self.io.read_due_ns.value
        now_ns = time.monotonic_ns()
        earliest_ns = max(now_ns, read_due_ns, self.io.next_send_ns.value)
        return not 0 < read_due_ns <= now_ns and earliest_ns + self.cfg.submission_budget_ns < submit_by_ns

    def check_error(self):
        if not self.process or (self.io.closing.value and not self.io.ready.value):
            return
        if not self.busy and self.pipe.poll():
            self.io.closing.value = True
            self._receive(None)
            raise RobotError("unsolicited XHand reply")
        require(self.process.is_alive() and not self.io.closing.value, "XHand owner unavailable", RobotError)

    def connect(self, *, check_abort) -> np.void:
        deadline_ns = time.monotonic_ns() + round(STARTUP_TIMEOUT_S * 1e9)
        self.launch("xhand-owner", run_hand, self.channels, self.io)
        try:
            self._request("connect", deadline_ns, check_abort)
            # 先取首帧，再允许后台采样覆盖缓冲区。
            initial = self.latest_feedback()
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

        hold_by_ns = time.monotonic_ns() + self.cfg.hold_max_age_ns
        if deadline_ns is not None:
            require(check_abort is not None, "stream hold requires cancellation checks")
            hold_by_ns = min(hold_by_ns, deadline_ns)

        op = "hold" if deadline_ns is None else "stream_hold"
        hold = commands.HandHold(time.monotonic_ns(), hold_by_ns)
        self._request(op, hold_by_ns, check_abort, attempt=hold)
        assert hold.hand_confirmed_ns is not None
        return hold.hand_confirmed_ns

    def hold_summary(self, *, reused):
        hold = self.last_hold
        if not hold:
            return {"outcome": "not_attempted"}

        code = hold.hand_write.return_code if hold.hand_write else None
        confirmed_ns = hold.hand_confirmed_ns
        if confirmed_ns:
            outcome = "confirmed_warning" if code else "confirmed"
        else:
            outcome = "submission_unknown" if hold.hand_submission_unknown else "rejected_before_write"
        return {
            "outcome": outcome,
            "reused": reused and bool(confirmed_ns),
            "code": code,
            "confirmed_ns": confirmed_ns,
            "request_id": hold.hand_request_id,
            "attempt_ns": hold.attempt_ns,
            "recovery_reason": self.io.safety.fault,
        }

    def calibrate_tactile(self, *, check_abort) -> None:
        # 复位前检查、复位和复位后验证各留一段时间。
        deadline_ns = time.monotonic_ns() + round(3 * self.cfg.tactile_calibration_timeout_s * 1e9)
        self._request("calibrate", deadline_ns, check_abort)

    def _receive(self, expected, attempt=None):
        reply_id, result, error, metadata = self.pipe.recv()
        require(
            reply_id == expected or (reply_id is None and error),
            "unexpected XHand reply id",
            HandCommandUnconfirmed,
        )
        if metadata is not None:
            self.tactile_metadata = metadata
        if error is not None:
            if attempt is not None:
                attempt.hand_error_reply = reply_id == expected
            raise error
        return result

    def _abort_request(self, op, exc):
        io = self.io
        writes_position = op in POSITION_COMMANDS
        io.cancel.value = True
        io.stop.set()

        # 仅子进程明确确认写入前取消时，普通停机才可继续按实测位置保持。
        if (
            type(exc) is OperationCancelled
            and op not in ("connect", "hold")
            and not (io.closing.value or io.emergency.is_set() or (writes_position and io.write.started_ns))
        ):
            return

        if op in HOLD_COMMANDS:
            io.safety.hold_failed.value = True
        if op == "calibrate":
            self.tactile_metadata = unconfirmed_calibration(self.tactile_metadata)
        io.closing.value = True
        if writes_position and isinstance(exc, (OSError, EOFError)):
            raise HandCommandUnconfirmed(f"XHand {op} acknowledgement lost") from exc

    def _await_reply(self, op, deadline, check_abort, attempt, started_ns):
        def service():
            # 取消后仍在原截止时间内回收响应，避免迟到回包串入下一请求。
            if check_abort and not self.io.cancel.value:
                try:
                    check_abort()
                except OperationCancelled:
                    self.io.cancel.value = True

        wait_owner(self.pipe.poll, deadline, service, op)
        result = self._receive(self._request_id, attempt)
        if op not in POSITION_COMMANDS:
            reject_if(time.monotonic_ns() >= deadline, f"late XHand {op} reply", TimeoutError)
            self.io.safety.require_ready()
            check_abort()
            return result

        confirmed_ns = time.monotonic_ns()
        write = self.io.write
        write_matches = (
            started_ns <= write.started_ns <= write.reply_ns <= confirmed_ns
            and write.return_code == result
        )
        require(write_matches, "missing matching XHand write", HandCommandUnconfirmed)

        if op == "stream":
            # 迟到的真实回执也要写进部分提交报告。
            attempt.hand_confirmed_ns = confirmed_ns
        reject_if(confirmed_ns >= deadline, "late XHand confirmation", CommandExpired)
        self.io.safety.require_ready()
        if op in HOLD_COMMANDS:
            attempt.stage, attempt.hand_confirmed_ns = "complete", confirmed_ns
        return result

    def _request(self, op, deadline, check_abort, stamp=None, attempt=None):
        self.check_error()
        require(not self.busy and (op == "connect" or self.is_connected), "XHand unavailable", RobotError)
        if check_abort:
            check_abort()
        io = self.io
        started_ns = time.monotonic_ns()
        reject_if(started_ns >= deadline, f"XHand {op} expired", CommandExpired)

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
            self.pipe.send((
                self._request_id, op, deadline, stamp,
                attempt.hand_target if attempt else None,
            ))
            return self._await_reply(op, deadline, check_abort, attempt, started_ns)
        except BaseException as exc:
            self._abort_request(op, exc)
            raise
        finally:
            self.busy = False
            if attempt:
                attempt.hand_write = io.snapshot_write()
            if op in HOLD_COMMANDS and io.hold_feedback_ns.value:
                attempt.hand_target, attempt.hand_feedback_ns = (
                    np.frombuffer(io.hold_target).copy(),
                    io.hold_feedback_ns.value,
                )

            # SDK 写入一旦开始，回执丢失也不能再复用上次保持。
            if op in ("stream", "home") and io.write.started_ns:
                self.last_hold = None

    def disconnect(self):
        self.io.closing.value = True
        timeout_s = SERIAL_DISCONNECT_TIMEOUT_S if self.cfg.comm_type == "serial" else SHUTDOWN_TIMEOUT_S
        exit_code = join_worker(self.process, timeout_s, kill_after=SHUTDOWN_TIMEOUT_S)
        try:
            if exit_code is None:
                return
            while self.pipe.poll():
                reply_id, result, error, _ = self.pipe.recv()
                if reply_id is not None:
                    continue
                if error:
                    raise error
                if result == "closed" and exit_code == 0:
                    return
            raise RobotError(f"XHand disconnect unconfirmed, exit={exit_code}")
        finally:
            self.close_handles()
