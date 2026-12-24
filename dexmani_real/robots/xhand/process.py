"""父进程独占手部命令通道，按实际 SDK 写入维护反馈和保持状态。"""

import threading
import time
from collections.abc import Callable
from multiprocessing.process import BaseProcess
from typing import Literal

import numpy as np

from dexmani_real.configs.devices.xhand import XHandConfig
from dexmani_real.robots import commands
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.xhand.controller import run_hand
from dexmani_real.robots.xhand.feedback import OVERCURRENT_WARNING_CODE, TACTILE_CHANNELS
from dexmani_real.robots.xhand.protocol import HOLD_COMMANDS, POSITION_COMMANDS, HandChannels
from dexmani_real.robots.xhand.tactile_calibration import unconfirmed_calibration
from dexmani_real.robots.xhand.xhand import CONNECT_TIMEOUT_S
from dexmani_real.utils.log import raise_cleanup_errors
from dexmani_real.utils.shared_memory import SPAWN, start_worker, try_lock

STARTUP_TIMEOUT_S = CONNECT_TIMEOUT_S + 3.0  # Spawn/import and open precede driver discovery.
SHUTDOWN_TIMEOUT_S = 1.0
# 原生 SDK 1.4.2 的 close_device() 会等串口读线程，单次等待读取就可能用满 1 秒。
# 另留时间让 owner 发回断开结果并退出，不延长在途命令的取消期限。
SERIAL_DISCONNECT_TIMEOUT_S = 2.0


class XHandProcess:
    def __init__(
        self, cfg: XHandConfig, *, motion: MotionAuthority, strict_crc: bool, tactile_channels=TACTILE_CHANNELS
    ):
        self.cfg = cfg
        self.channels = tactile_channels
        self.io = HandChannels(cfg, motion, strict_crc)
        self.pipe, self.child_pipe = SPAWN.Pipe()
        self.process: BaseProcess | None = None
        self._rpc_lock = threading.Lock()
        self._request_id = 0
        self.on_hold: Callable[[commands.HandHold], None] | None = None
        self._fault: BaseException | None = None
        self._unconfirmed_ns = 0
        self.last_hold: commands.HandHold | None = None
        self.unconfirmed_hold: str | None = None
        self.feedback_timestamp_ns = 0  # 父进程实际消费的最后一帧，不能用未读取的最新时间续期。
        self.tactile_metadata: dict[str, dict] = {"tactile_reset": {}, "tactile_calibration": {}}

    @property
    def hold_confirmed_ns(self):
        return self.last_hold.hand_confirmed_ns if self.last_hold else None

    @property
    def is_connected(self) -> bool:
        return bool(self.process and self.process.is_alive() and self.io.ready.value and not self.io.closing.value)

    @property
    def is_closed(self):
        return self.process is None and self.pipe.closed

    @property
    def send_started_ns(self):
        return self.io.writes[0].started_ns

    @property
    def write_attempted(self) -> bool:
        """发送间隔跨请求保留。当前写入若仍在途，也不能当作从未尝试。"""
        return bool(self.io.next_send_ns.value or self.send_started_ns)

    @property
    def overcurrent_latched(self) -> bool:
        """过流已触发停机时，只有人工恢复允许再次写入。"""
        return bool(self.io.safety.overcurrent_ns.value)

    @property
    def feedback_after_ns(self) -> int:
        """连续丢帧、串口超时或未确认写入后，流式控制须等新反馈。"""
        return max(self.io.stream_gap_ns.value, self._unconfirmed_ns)

    @property
    def strict_after_ns(self) -> int:
        """回位、停稳和保持不能跨过单次丢帧。"""
        return max(self.io.last_invalid_read_ns.value, self._unconfirmed_ns)

    def feedback_interrupted(self, since_ns: int | None = None) -> bool:
        """等待丢帧或未确认写入后的新实测。若已有参考，还要拒绝跨缺口的连续跟随。"""
        return self.feedback_timestamp_ns <= self.feedback_after_ns or (
            since_ns is not None and self.feedback_after_ns > since_ns
        )

    def submission_fits(self, submit_by_ns: int) -> bool:
        """臂发布前，扣除尚未完成的读、发送间隔及一次手部收发的预计用时。"""
        read_due = self.io.read_due_ns.value
        now = time.monotonic_ns()
        if 0 < read_due <= now:
            return False  # 强制读已超出预算，不能把迟迟未返回当作空闲。
        earliest = max(now, read_due, self.io.next_send_ns.value)
        return earliest + self.cfg.submission_budget_ns < submit_by_ns

    def check_error(self):
        if self._fault is not None:
            raise self._fault
        # 连接取消时尚未启动后台采样，关闭回执由 disconnect 读取。
        if self.io.closing.value and not self.io.ready.value:
            return
        # 已上报时保留 SDK 原因，尚未上报时也不能用旧反馈恢复运动。
        with try_lock(self._rpc_lock) as acquired:
            if self.process is not None and acquired:
                if self.pipe.poll():
                    reply = self._receive_reply()
                    error = reply[1] if reply is not None else None
                    self._fault = error or commands.RobotError(
                        f"XHand owner exited unexpectedly ({self.process.exitcode})"
                    )
                    self.io.closing.value = True
                    raise self._fault
                if not self.process.is_alive():
                    raise commands.RobotError(f"XHand owner exited ({self.process.exitcode})")
        if self.io.closing.value:
            raise commands.RobotError("XHand owner closed to new requests")

    def connect(self, *, cancel_requested) -> np.ndarray:
        if self.process is not None or self.pipe.closed:
            raise commands.RobotError("XHand process is single-use")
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
        """连接时先消费首帧，再允许后台采样。"""
        self.check_error()
        frame = self.io.feedback.latest_row()
        self.feedback_timestamp_ns = int(frame["timestamp_ns"][0])
        return frame

    def submit(
        self,
        target: np.ndarray,
        *,
        feedback_timestamp_ns: int,
        deadline_ns: int,
        check_abort,
        mode: Literal["stream", "direct"] = "stream",
        tor_max=None,
        attempt: commands.CommandSubmission | None = None,
    ) -> int:
        """流式跟随服从臂停止信号。回位用 direct。"""
        return self._request(
            mode,
            deadline_ns,
            check_abort=check_abort,
            attempt=attempt,
            target=target,
            tor_max=self.cfg.tor_max if tor_max is None else tor_max,
            feedback_timestamp_ns=feedback_timestamp_ns,
        )

    def recover(self, requested_ns: int, *, check_abort) -> bool:
        code = self._request(
            "recover",
            time.monotonic_ns() + self.cfg.hold_max_age_ns,
            requested_ns=requested_ns,
            check_abort=check_abort,
        )
        return code == 0 and not self.overcurrent_latched

    def hold(self, *, mode: Literal["stream", "hold"], deadline_ns: int | None = None, check_abort=None) -> int:
        """返回父进程确认时间。普通停机复用上次有效保持，流式保持独立确认。"""
        if mode not in ("stream", "hold") or (mode == "stream" and check_abort is None):
            raise ValueError("expected stream with cancellation checks or a shutdown hold")
        if self.overcurrent_latched:
            raise commands.HandOvercurrent("hand_overcurrent")
        if mode == "hold" and self.hold_confirmed_ns is not None:
            self.check_error()
            return self.hold_confirmed_ns
        deadline = time.monotonic_ns() + self.cfg.hold_max_age_ns
        if deadline_ns is not None:
            deadline = min(deadline, deadline_ns)
        self._request("stream_hold" if mode == "stream" else "hold", deadline, check_abort=check_abort)
        assert self.hold_confirmed_ns is not None
        return self.hold_confirmed_ns

    def hold_summary(self, *, reused: bool) -> dict:
        hold = self.last_hold
        writes = hold.hand_writes if hold else []
        code = writes[-1].return_code if writes else None
        if hold and hold.hand_confirmed_ns:
            outcome = "confirmed" if code == 0 else "confirmed_warning"
        elif hold is None:
            outcome = "not_attempted"
        else:
            outcome = "submission_unknown" if writes or self.io.closing.value else "rejected_before_write"
        return {
            "outcome": outcome,
            "reused": reused and bool(hold and hold.hand_confirmed_ns),
            "request_id": hold.hand_request_id if hold else None,
            "attempt_ns": hold.attempt_ns if hold else None,
            "code": code,
            "confirmed_ns": self.hold_confirmed_ns,
            "recovery_reason": self.io.safety.fault,
            "recovery_after_ns": self.io.safety.recovery_after_ns,
        }

    def calibrate_tactile(self, *, cancel_requested) -> bool:
        # Driver has separate pre/post sampling budgets; reset itself also calls the SDK.
        deadline = time.monotonic_ns() + round(3 * self.cfg.tactile_calibration_timeout_s * 1e9)
        return self._request("calibrate", deadline, check_abort=cancel_check(cancel_requested))

    def _receive_reply(self, op: str | None = None):
        """统一消费回执。主动请求要求编号匹配；后台检查和退出排空时允许 EOF。"""
        failure = (
            commands.HandCommandUnconfirmed if op in POSITION_COMMANDS and self.send_started_ns else commands.RobotError
        )
        try:
            reply_id, result, error, metadata = self.pipe.recv()
        except (EOFError, ConnectionResetError) as exc:
            if op is None:
                return None
            raise failure(f"XHand owner exited during {op}") from exc
        if op is not None and reply_id != self._request_id:
            if reply_id is None and error is not None:
                raise error  # 后台采样/断开失败，不能当作当前命令的回执。
            raise failure(f"unexpected XHand reply {reply_id}, expected {self._request_id}")
        if metadata is not None:
            self.tactile_metadata = metadata
        return result, error

    def _request(self, op, deadline_ns, *, check_abort, attempt=None, **args):
        self.check_error()
        with try_lock(self._rpc_lock) as acquired:
            if not acquired:
                raise commands.RobotError("XHand request already in flight")
            if self.process is None or self.io.closing.value or (op != "connect" and not self.io.ready.value):
                raise commands.RobotError("XHand owner unavailable")
            if check_abort is not None:
                check_abort()
            if time.monotonic_ns() >= deadline_ns:
                raise commands.CommandExpired(f"XHand {op} expired before submission")
            if op in POSITION_COMMANDS:
                self.io.clear_writes()
            self._request_id += 1
            if op in HOLD_COMMANDS:
                self.io.hold_feedback_ns.value = 0
                self.last_hold = attempt = commands.HandHold(time.monotonic_ns(), deadline_ns)
                if self.on_hold is not None:
                    self.on_hold(attempt)
            if attempt is not None:
                attempt.hand_request_id = self._request_id

            try:
                return self._exchange(op, args, deadline_ns, check_abort, attempt)
            except BaseException as exc:
                if self.io.closing.value:
                    self._fault = commands.RobotError(f"XHand owner retired during {op}: {exc}")
                    self._fault.__cause__ = exc
                elif op in HOLD_COMMANDS and not isinstance(exc, commands.HandOvercurrent):
                    self._record_hold_failure(op, exc)
                raise

    def _exchange(self, op, args, deadline_ns, check_abort, attempt):
        """SDK 写入和父进程收到确认受同一截止时间约束，超时后能否保持取决于两者。"""
        reply = None
        sdk_reply_ns = None
        try:
            deadline_ns, cancelled, reply = self._send_and_wait(op, args, deadline_ns, check_abort)
        finally:
            if reply is None:
                # 通道失去同步。先阻止下一次写入，再保存可能尚未完成的 SDK 记录。
                self.io.closing.value = True
                if op == "calibrate":
                    self.tactile_metadata = unconfirmed_calibration(self.tactile_metadata)
            if op in POSITION_COMMANDS:
                code = reply[0] if reply is not None and reply[1] is None else None
                sdk_reply_ns = self._record_position(attempt, code)

        result, error = reply
        now = time.monotonic_ns()
        if error is not None:
            if now >= deadline_ns and not self._rejected_before_write(op, error):
                self.io.closing.value = True
            raise error
        if op in POSITION_COMMANDS and sdk_reply_ns is None:
            self.io.closing.value = True
            raise commands.HandCommandUnconfirmed(f"XHand {op} missing matching SDK reply")
        if now >= deadline_ns:
            # SDK 已按期写入时仍须中止本次动作，但可沿用通道请求停机保持。
            if op == "stream" and result == 0 and sdk_reply_ns is not None and sdk_reply_ns < deadline_ns:
                raise commands.HandReplyLate(now, deadline_ns) from cancelled
            self._raise_timeout(op, cancelled)

        if isinstance(attempt, commands.HandHold):
            self._confirm_hold(op, attempt, result, now)
        elif op not in POSITION_COMMANDS and check_abort is not None:
            # 位置命令的调用方必须先记下实际提交，再处理同时到达的停止信号。
            if cancelled is not None:
                raise cancelled
            check_abort()
        return result

    def _record_position(
        self, attempt: commands.CommandSubmission | commands.HandHold | None, code: int | None
    ) -> int | None:
        """共享槽记录确实进过 SDK 的调用。只有末次回包与请求一致，才信任其时间。"""
        sdk_reply_ns = None
        if self.send_started_ns or code is not None:
            last = self.io.snapshot_writes(attempt.hand_writes if attempt else None)
            if (
                last
                and last.started_ns
                and last.reply_ns
                and last.started_ns <= last.reply_ns
                and last.return_code == code
            ):
                sdk_reply_ns = last.reply_ns
            else:
                self._unconfirmed_ns = time.monotonic_ns()

        if isinstance(attempt, commands.HandHold):
            if self.io.hold_feedback_ns.value:
                attempt.hand_target = np.frombuffer(self.io.hold_target).copy()
                attempt.hand_feedback_timestamp_ns = self.io.hold_feedback_ns.value
                attempt.stage = "hand_submission"
        elif self.send_started_ns or code is not None:
            self.last_hold = None
        return sdk_reply_ns

    def _rejected_before_write(self, op: str, error: BaseException) -> bool:
        """编号匹配且明确拒绝写入的回执即使迟到，也可继续使用该通道。"""
        if self.send_started_ns:
            return False
        if op == "stream":
            return isinstance(error, commands.CommandExpired)
        return op in HOLD_COMMANDS and isinstance(error, (commands.CommandExpired, commands.FeedbackUnavailable))

    def _confirm_hold(self, op: str, hold: commands.HandHold, code: int, now_ns: int) -> None:
        if code == OVERCURRENT_WARNING_CODE:
            if op == "recover":
                return  # 人工恢复始终要求无告警的回执。
            if not self.io.safety.warn_only.value:
                raise commands.HandOvercurrent("hand_hold_overcurrent")
        hold.stage = "complete"
        hold.hand_confirmed_ns = now_ns
        self.unconfirmed_hold = None
        self.io.safety.hold_failed_ns.value = 0

    def _send_and_wait(self, op, args, deadline_ns, check_abort):
        """取消时通知子进程，仍在剩余时间内回收回执，避免误判已写入的动作。"""
        self.io.cancel.value = False
        try:
            self.pipe.send((self._request_id, op, deadline_ns, args))
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise commands.RobotError(f"XHand owner unavailable during {op}") from exc
        cancelled = None
        while True:
            remaining = (deadline_ns - time.monotonic_ns()) / 1e9
            if self.pipe.poll(min(0.005, max(0, remaining))):
                return deadline_ns, cancelled, self._receive_reply(op)
            if remaining <= 0:
                self._raise_timeout(op, cancelled)
            if check_abort is not None and cancelled is None:
                try:
                    check_abort()
                except commands.OperationCancelled as exc:
                    self.io.cancel.value = True
                    cancelled = exc
                    deadline_ns = min(deadline_ns, time.monotonic_ns() + round(SHUTDOWN_TIMEOUT_S * 1e9))

    def _raise_timeout(self, op, cancelled):
        self.io.closing.value = True
        if op in POSITION_COMMANDS and self.send_started_ns:
            raise commands.HandCommandUnconfirmed(
                "XHand write attempted; acknowledgement missed deadline"
            ) from cancelled
        if cancelled is not None:
            raise cancelled
        if op in POSITION_COMMANDS:
            raise commands.CommandExpired("XHand command expired before SDK submission")
        raise TimeoutError(f"XHand {op} acknowledgement timed out")

    def _record_hold_failure(self, op: str, error: BaseException) -> None:
        """只记录保护起点和未确认写入的原因，不缓存或重抛旧异常。"""
        if self.send_started_ns:
            self.unconfirmed_hold = str(error)
        elif op == "recover":
            return  # 过早按 B，保留原保护状态。
        elif op == "stream_hold" and (
            isinstance(error, commands.HandFeedbackGap)
            or not isinstance(error, (commands.CommandExpired, commands.FeedbackUnavailable))
        ):
            return  # 缺帧等待或写入前撤销。普通停机仍可请求保持。
        self.io.stop.set()
        self.io.safety.hold_failed_ns.value = time.monotonic_ns()

    def disconnect(self):
        self.io.closing.value = True
        errors: list[tuple[str, BaseException]] = []
        # spawn 失败时也要关闭句柄，只有启动过的进程才有退出码和断开回执。
        process = self.process if self.process and self.process.pid is not None else None
        if process is not None:
            # 先让 owner 自行断开。终端信号已屏蔽，超时后只剩强制退出。
            grace_s = SERIAL_DISCONNECT_TIMEOUT_S if self.cfg.comm_type == "serial" else SHUTDOWN_TIMEOUT_S
            for stop, timeout_s in ((None, grace_s), (process.kill, SHUTDOWN_TIMEOUT_S)):
                if not process.is_alive():
                    break
                if stop is not None:
                    stop()
                try:
                    process.join(timeout_s)
                except KeyboardInterrupt as exc:
                    errors.append(("join", exc))
            if process.is_alive():
                raise TimeoutError("XHand owner still alive; disconnect unresolved")
        with try_lock(self._rpc_lock, SHUTDOWN_TIMEOUT_S) as acquired:
            if not acquired:
                raise TimeoutError("XHand RPC caller still owns the pipe during disconnect")
            if process is not None:
                closed = False
                while self.pipe.poll() and (reply := self._receive_reply()) is not None:
                    result, issue = reply
                    if isinstance(result, str) and result == "closed":
                        closed = True
                    if issue is not None:
                        errors.append(("disconnect" if closed else "owner", issue))
                if not errors and (process.exitcode != 0 or not closed):
                    status = "confirmed" if closed else "unconfirmed"
                    error = commands.RobotError(f"XHand owner exited ({process.exitcode}), SDK disconnect {status}")
                    errors.append(("disconnect", error))
            if self.process is not None:
                self.process.close()
                self.process = None
            self.pipe.close()
            self.child_pipe.close()
        raise_cleanup_errors("XHand", errors)


def cancel_check(cancel_requested):
    def check():
        if cancel_requested():
            raise commands.OperationCancelled("XHand operation cancelled")

    return check
