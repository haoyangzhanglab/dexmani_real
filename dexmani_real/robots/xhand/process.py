import time
from collections.abc import Callable
from multiprocessing.process import BaseProcess

import numpy as np

from dexmani_real.robots import commands
from dexmani_real.robots.xhand.controller import run_hand
from dexmani_real.robots.xhand.feedback import OVERCURRENT_WARNING_CODE, TACTILE_CHANNELS
from dexmani_real.robots.xhand.protocol import HOLD_COMMANDS, POSITION_COMMANDS, HandChannels
from dexmani_real.robots.xhand.tactile_calibration import unconfirmed_calibration
from dexmani_real.robots.xhand.xhand import CONNECT_TIMEOUT_S
from dexmani_real.utils import reject_if, require
from dexmani_real.utils.shared_memory import SPAWN, close_worker, join_worker, start_worker, wait_owner

STARTUP_TIMEOUT_S = CONNECT_TIMEOUT_S + 3.0
SHUTDOWN_TIMEOUT_S = 1.0
# 原生 SDK 1.4.2 的 close_device() 会等串口读线程，单次等待读取就可能用满 1 秒。
# 另留时间让 owner 发回断开结果并退出，不延长在途命令的取消期限。
SERIAL_DISCONNECT_TIMEOUT_S = 2.0


class XHandProcess:
    def __init__(self, cfg, *, motion, tactile_channels=TACTILE_CHANNELS):
        self.cfg, self.channels = cfg, tactile_channels
        self.io = HandChannels(motion)
        self.pipe, self.child_pipe = SPAWN.Pipe()
        self.process: BaseProcess | None = None
        self.busy = False  # 控制线程是唯一请求方，轮询回调只检查健康状态。
        self._request_id = 0
        self.on_hold: Callable[[commands.HandHold], None] | None = None
        self.last_hold: commands.HandHold | None = None
        self.tactile_metadata: dict[str, dict] = {"tactile_reset": {}, "tactile_calibration": {}}

    @property
    def hold_confirmed_ns(self):
        return self.last_hold.hand_confirmed_ns if self.last_hold else None

    @property
    def is_connected(self) -> bool:
        return bool(self.process and self.process.is_alive() and self.io.ready.value and not self.io.closing.value)

    def submission_fits(self, submit_by_ns: int) -> bool:
        """臂发布前，扣除尚未完成的读、发送间隔及一次手部收发的预计用时。"""
        read_due, now = self.io.read_due_ns.value, time.monotonic_ns()
        if 0 < read_due <= now:
            return False  # 强制读已超出预算，不能把迟迟未返回当作空闲。
        earliest = max(now, read_due, self.io.next_send_ns.value)
        return earliest + self.cfg.submission_budget_ns < submit_by_ns

    def check_error(self):
        if not self.process or (self.io.closing.value and not self.io.ready.value):
            return
        if not self.busy and self.pipe.poll():
            self.io.closing.value = True
            self._receive(None)
            raise commands.RobotError("unsolicited XHand reply")
        require(self.process.is_alive() and not self.io.closing.value, "XHand owner unavailable", commands.RobotError)

    def connect(self, *, cancel_requested) -> np.ndarray:
        reject_if(self.process is not None or self.pipe.closed, "XHand process is single-use", commands.RobotError)
        deadline = time.monotonic_ns() + round(STARTUP_TIMEOUT_S * 1e9)
        self.process = SPAWN.Process(
            target=run_hand, args=(self.cfg, self.channels, self.io, self.child_pipe), name="xhand-owner"
        )
        start_worker(self.process)
        self.child_pipe.close()
        try:
            self._request("connect", deadline, check_abort=cancel_check(cancel_requested))
            initial = self.latest_feedback()
            self.io.ready.value = True
            return initial
        except BaseException:
            self.io.closing.value = True
            raise

    def latest_feedback(self) -> np.ndarray:
        self.check_error()
        return self.io.feedback.latest_row()

    def submit(self, target, stamp, deadline_ns, check_abort, *, tor_max=None, attempt=None):
        if attempt is None:
            deadline_ns = min(deadline_ns, stamp + self.cfg.feedback_max_age_ns)
        mode = "stream" if attempt is not None else "direct"
        limits = self.cfg.tor_max if tor_max is None else tor_max
        args = {"target": target, "tor_max": limits, "feedback_timestamp_ns": stamp}
        return self._request(mode, deadline_ns, check_abort=check_abort, attempt=attempt, **args)

    def hold(self, *, deadline_ns: int | None = None, check_abort=None) -> int:
        """返回父进程确认时间。普通停机复用上次有效保持，流式保持独立确认。"""
        self.io.safety.require_ready()
        if deadline_ns is None and self.hold_confirmed_ns is not None:
            self.check_error()
            return self.hold_confirmed_ns
        deadline = time.monotonic_ns() + self.cfg.hold_max_age_ns
        if deadline_ns is not None:
            require(check_abort is not None, "stream hold requires cancellation checks")
            deadline = min(deadline, deadline_ns)
        self._request("stream_hold" if deadline_ns is not None else "hold", deadline, check_abort=check_abort)
        assert self.hold_confirmed_ns is not None
        return self.hold_confirmed_ns

    def hold_summary(self, *, reused):
        hold = self.last_hold
        if not hold:
            return {"outcome": "not_attempted"}
        code = hold.hand_write.return_code if hold.hand_write else None
        confirmed = hold.hand_confirmed_ns
        if confirmed:
            outcome = "confirmed_warning" if code else "confirmed"
        else:
            outcome = "submission_unknown" if hold.hand_write or self.io.closing.value else "rejected_before_write"
        status = {"outcome": outcome, "reused": reused and bool(confirmed), "code": code, "confirmed_ns": confirmed}
        status.update(request_id=hold.hand_request_id, attempt_ns=hold.attempt_ns, recovery_reason=self.io.safety.fault)
        return status

    def calibrate_tactile(self, *, cancel_requested) -> bool:
        # 复位前检查、SDK 复位和复位后采样各预留一段时间。
        deadline = time.monotonic_ns() + round(3 * self.cfg.tactile_calibration_timeout_s * 1e9)
        return self._request("calibrate", deadline, check_abort=cancel_check(cancel_requested))

    def _receive(self, expected):
        reply_id, result, error, metadata = self.pipe.recv()
        if reply_id != expected and not (reply_id is None and error):
            raise commands.HandCommandUnconfirmed("unexpected XHand reply id")
        if metadata is not None:
            self.tactile_metadata = metadata
        if error is not None:
            raise error
        return result

    def _request(self, op, deadline_ns, *, check_abort, attempt=None, **args):
        """单个在途请求，响应必须同时匹配请求号和共享 SDK 回执。取消后不复用失步的管道。"""
        io = self.io
        self.check_error()
        require(not self.busy and (op == "connect" or self.is_connected), "XHand unavailable", commands.RobotError)
        if check_abort:
            check_abort()
        now = time.monotonic_ns()
        reject_if(now >= deadline_ns, f"XHand {op} expired", commands.CommandExpired)
        self._request_id += 1
        position, hold = op in POSITION_COMMANDS, op in HOLD_COMMANDS
        if position:
            io.write.started_ns = io.write.reply_ns = 0
        if hold:
            io.hold_feedback_ns.value = 0
            self.last_hold = attempt = commands.HandHold(now, deadline_ns)
            if self.on_hold:
                self.on_hold(attempt)
        if attempt is not None:
            attempt.hand_request_id = self._request_id

        def service():
            # 普通停止可与 SDK 回包交错。通知子进程取消，仍在原期限内收回该请求。
            if check_abort and not io.cancel.value:
                try:
                    check_abort()
                except commands.OperationCancelled:
                    io.cancel.value = True

        self.busy, io.cancel.value = True, False
        try:
            self.pipe.send((self._request_id, op, deadline_ns, args))
            wait_owner(self.pipe.poll, deadline_ns, service, op)
            result = self._receive(self._request_id)
            confirmed = time.monotonic_ns()
            if position:
                write = io.write
                if not (now <= write.started_ns <= write.reply_ns <= confirmed and write.return_code == result):
                    raise commands.HandCommandUnconfirmed("missing matching XHand write")
                if op == "stream":
                    attempt.hand_confirmed_ns = confirmed
                    if result == OVERCURRENT_WARNING_CODE and not io.safety.warn_only.value:
                        raise commands.HandOvercurrent("XHand overcurrent")
                reject_if(confirmed >= deadline_ns, "late XHand confirmation", commands.CommandExpired)
                if hold:
                    io.safety.require_ready()
                    attempt.stage, attempt.hand_confirmed_ns = "complete", confirmed
            else:
                reject_if(confirmed >= deadline_ns, f"late XHand {op} reply", TimeoutError)
                check_abort()
            return result
        except BaseException as exc:
            io.cancel.value = True
            io.stop.set()
            # 子进程确认写入前撤销，普通停机仍能按实测位置保持。
            if (
                type(exc) is commands.OperationCancelled
                and op not in ("connect", "hold")
                and not (io.closing.value or io.emergency.is_set() or (position and io.write.started_ns))
            ):
                raise
            if hold:
                io.safety.hold_failed.value = True
            if op == "calibrate":
                self.tactile_metadata = unconfirmed_calibration(self.tactile_metadata)
            # 管道未对齐时不可继续下发，包括保持。关闭时仍要收取断开回执。
            io.closing.value = True
            if position and isinstance(exc, (OSError, EOFError)):
                raise commands.HandCommandUnconfirmed(f"XHand {op} acknowledgement lost") from exc
            raise
        finally:
            self.busy = False
            if position and attempt is not None:
                attempt.hand_write = io.snapshot_write()
            if hold and io.hold_feedback_ns.value:
                attempt.hand_target = np.frombuffer(io.hold_target).copy()
                attempt.hand_feedback_timestamp_ns = io.hold_feedback_ns.value
            if position and not hold and io.write.started_ns:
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
                if reply_id is None:
                    if error:
                        raise error
                    if result == "closed" and status == 0:
                        return
            raise commands.RobotError(f"XHand disconnect unconfirmed, exit={status}")
        finally:
            close_worker(self)


def cancel_check(cancel_requested):
    def check():
        reject_if(cancel_requested(), "XHand operation cancelled", commands.OperationCancelled)

    return check
