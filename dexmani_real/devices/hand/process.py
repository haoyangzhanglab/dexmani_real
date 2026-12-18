"""父进程独占手部命令通道，按实际 SDK 写入维护反馈和保持状态。"""

import ctypes
import pickle
import threading
import time
from multiprocessing.process import BaseProcess
from select import PIPE_BUF
from typing import Literal

import numpy as np

from dexmani_real.configs.xhand import FEEDBACK_HZ, HandConfig
from dexmani_real.devices.commands import (
    CommandExpired,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    HandReplyLate,
    HandWrite,
    HoldResult,
    OperationCancelled,
    RobotError,
)
from dexmani_real.devices.hand.controller import POSITION_COMMANDS, run_hand
from dexmani_real.devices.hand.feedback import HAND_STATE_DTYPE, OVERCURRENT_WARNING_CODE, TACTILE_CHANNELS
from dexmani_real.devices.hand.xhand import CONNECT_TIMEOUT_S, SDKWrite
from dexmani_real.geometry.robot_model import XHAND_RATED_LIMITS
from dexmani_real.utils.ipc import SPAWN, SharedSnapshot, start_worker, try_lock
from dexmani_real.utils.log import raise_cleanup_errors
from dexmani_real.utils.timing import sample_is_fresh

STARTUP_TIMEOUT_S = CONNECT_TIMEOUT_S + 3.0  # Spawn/import and open precede driver discovery.
SHUTDOWN_TIMEOUT_S = 1.0
HOLD_FEEDBACK_MAX_AGE_S = 4 / FEEDBACK_HZ


class _HandIO:
    def __init__(self, cfg, motion):
        self.stop = motion.stop_signal if motion is not None else None
        self.emergency = motion.emergency_signal if motion is not None else None
        # 每次都消费整帧，沿用 SharedSnapshot 的只读副本，无需在父进程逐字段重组。
        self.feedback = SharedSnapshot([("frame", HAND_STATE_DTYPE, (1,))])
        self.writes = SPAWN.RawArray(SDKWrite, cfg.crc_retries + 1)
        self.last_invalid_read_ns = SPAWN.RawValue(ctypes.c_int64, 0)
        self.ready = SPAWN.RawValue("b", False)  # Parent has copied the command-initializing sample.
        self.cancel = SPAWN.RawValue("b", False)
        self.closing = SPAWN.RawValue("b", False)


class XHandProcess:
    def __init__(self, cfg: HandConfig, *, tactile_channels=TACTILE_CHANNELS, defer_crc=True, motion=None):
        self.cfg = cfg
        self.channels = tactile_channels
        self.defer_crc = defer_crc
        self.io = _HandIO(cfg, motion)
        self.pipe, self.child_pipe = SPAWN.Pipe()
        self.process: BaseProcess | None = None
        self._rpc_lock = threading.Lock()
        self._request_id = 0
        self._fault: BaseException | None = None
        self._unconfirmed_ns = 0
        self._last_reply_ns = 0
        # 首次连接和每次位置写入后都需要保持。输出上限与保持回执相互独立。
        self._hold_tor_max = cfg.tor_max
        self.hold_result = HoldResult()
        self.feedback_timestamp_ns = 0  # 父进程实际消费的最后一帧，不能用未读取的最新时间续期。
        self.tactile_reset_metadata: dict[str, object] = {}
        self.tactile_calibration_metadata: dict[str, object] = {}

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
    def feedback_after_ns(self) -> int:
        """读 CRC、串口读超时或写入未确认之后，必须消费新的关节查询。"""
        return max(self.io.last_invalid_read_ns.value, self._unconfirmed_ns)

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
                    self._fault = error or RobotError(f"XHand owner exited unexpectedly ({self.process.exitcode})")
                    self.io.closing.value = True
                    raise self._fault
                if not self.process.is_alive():
                    raise RobotError(f"XHand owner exited ({self.process.exitcode})")
        if self.io.closing.value:
            raise RobotError("XHand owner closed to new requests")

    def connect(self, *, cancel_requested) -> np.ndarray:
        if self.process is not None or self.pipe.closed:
            raise RobotError("XHand process is single-use")
        deadline = time.monotonic_ns() + round(STARTUP_TIMEOUT_S * 1e9)
        self.process = SPAWN.Process(
            target=run_hand,
            args=(self.cfg, self.channels, self.defer_crc, self.io, self.child_pipe),
            name="xhand-owner",
        )
        start_worker(self.process)
        self.child_pipe.close()
        try:
            sequence = self._rpc("connect", deadline, check_abort=cancel_check(cancel_requested))
            initial = self.latest_feedback(minimum_sequence=sequence)
            self.io.ready.value = True
            return initial
        except BaseException:
            self.io.closing.value = True
            raise

    def latest_feedback(self, *, minimum_sequence: int = 1) -> np.ndarray:
        """SharedSnapshot 已缓存只读帧。主动查询必须读到回执对应的序列或更新的帧。"""
        self.check_error()
        snapshot = self.io.feedback.read(minimum_sequence=minimum_sequence)
        if snapshot is None:
            raise FeedbackUnavailable("requested XHand feedback unavailable")
        frame = snapshot[0]["frame"]
        self.feedback_timestamp_ns = int(frame["timestamp_ns"][0])
        return frame

    def submit(
        self,
        target: np.ndarray,
        *,
        feedback_timestamp_ns: int,
        deadline_ns: int,
        check_abort,
        mode: Literal["stream", "direct", "hold"] = "stream",
        tor_max=None,
        writes=None,
    ) -> int:
        """流式跟随服从臂停止信号。回位用 direct，停机保持用 hold。"""
        return self._rpc(
            mode,
            deadline_ns,
            check_abort=check_abort,
            writes=writes,
            target=target,
            tor_max=self.cfg.tor_max if tor_max is None else tor_max,
            feedback_timestamp_ns=feedback_timestamp_ns,
        )

    def hold(self, *, mode: Literal["stream", "hold"], deadline_ns: int | None = None, check_abort=None) -> HoldResult:
        """流式保持服从臂停止信号。停机时明确使用 hold，允许在臂停止后单独保持手部。"""
        if mode not in ("stream", "hold") or (mode == "stream" and check_abort is None):
            raise ValueError("expected stream with cancellation checks or a shutdown hold")
        # 停机复用上一回执，过流后不可通过重复 stop/close 隐式重发。
        if mode == "hold" and self.hold_result.status != "unconfirmed":
            self.check_error()
            return self.hold_result
        # 流式重试可能在读取反馈时失败。未发生新写入前保留上一次过流回执。
        if self.hold_result.status == "acknowledged":
            self.hold_result = HoldResult()
        age = min(self.cfg.feedback_max_age_s, HOLD_FEEDBACK_MAX_AGE_S)

        def deadline(stamp_ns):
            expires = stamp_ns + int(age * 1e9)
            return expires if deadline_ns is None else min(expires, deadline_ns)

        sample = self.latest_feedback()[0]
        stamp = int(sample["timestamp_ns"])
        after_ns = max(self._last_reply_ns, self.feedback_after_ns)
        now = time.monotonic_ns()
        if stamp <= after_ns or not sample_is_fresh(stamp, age, now):
            sequence = self._rpc("read", deadline(now), check_abort=check_abort)
            if sequence is None:
                return HoldResult()
            sample = self.latest_feedback(minimum_sequence=sequence)[0]
            stamp = int(sample["timestamp_ns"])
            if stamp <= after_ns or not sample_is_fresh(stamp, age, time.monotonic_ns()):
                return HoldResult()
        measured = sample["qpos"]
        if not np.isfinite(measured).all():  # clip 会把无穷值变成有效的限位目标。
            return HoldResult()
        target = np.clip(measured, *XHAND_RATED_LIMITS)
        code = self.submit(
            target,
            mode=mode,
            tor_max=self._hold_tor_max,
            feedback_timestamp_ns=stamp,
            deadline_ns=deadline(stamp),
            check_abort=check_abort,
        )
        if code == OVERCURRENT_WARNING_CODE:
            self.hold_result = HoldResult("overcurrent")
        else:
            self._hold_tor_max = self.cfg.tor_max
            self.hold_result = HoldResult("acknowledged", time.monotonic_ns())
        return self.hold_result

    def calibrate_tactile(self, *, cancel_requested) -> bool:
        # Driver has separate pre/post sampling budgets; reset itself also calls the SDK.
        deadline = time.monotonic_ns() + round(3 * self.cfg.tactile_calibration_timeout_s * 1e9)
        return self._rpc("calibrate", deadline, check_abort=cancel_check(cancel_requested))

    def _receive_reply(self, op: str | None = None):
        """统一消费回执。主动请求要求编号匹配；后台检查和退出排空时允许 EOF。"""
        failure = HandCommandUnconfirmed if op in POSITION_COMMANDS and self.send_started_ns else RobotError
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
            self.tactile_reset_metadata, self.tactile_calibration_metadata = metadata
        return result, error

    def _rpc(self, op, deadline_ns, *, check_abort=None, writes=None, **args):
        self.check_error()
        with try_lock(self._rpc_lock) as acquired:
            if not acquired:
                raise RobotError("XHand request already in flight")
            if self.process is None or self.io.closing.value or (op != "connect" and not self.io.ready.value):
                raise RobotError("XHand owner unavailable")
            if check_abort is not None:
                check_abort()
            if time.monotonic_ns() >= deadline_ns:
                raise CommandExpired(f"XHand {op} expired before submission")
            self._request_id += 1
            packet = pickle.dumps((self._request_id, op, deadline_ns, args))
            # 单次请求有界，避免 owner 阻塞在 SDK 时父进程又阻塞在发送上。
            if len(packet) + 4 > PIPE_BUF:
                raise ValueError("XHand request exceeds fixed-size command payload")
            return self._exchange(op, packet, deadline_ns, check_abort, tor_max=args.get("tor_max"), writes=writes)

    def _record_writes(self, tor_max, code: int | None, writes: list[HandWrite] | None) -> bool:
        if not self.send_started_ns and code is None:
            return False  # 写入前取消或失败，不计为未确认写入。
        self._hold_tor_max = tor_max
        if self.hold_result.status != "unconfirmed":
            self.hold_result = HoldResult()
        last = None
        for slot in self.io.writes:
            if not slot.started_ns:
                break
            last = slot
            self._last_reply_ns = slot.reply_ns
            if writes is not None:
                writes.append(
                    HandWrite(
                        started_ns=slot.started_ns,
                        reply_ns=slot.reply_ns or None,
                        return_code=slot.return_code if slot.reply_ns else None,
                    )
                )
        if last is not None and 0 < last.started_ns <= last.reply_ns and last.return_code == code:
            return True
        self._unconfirmed_ns = time.monotonic_ns()
        return False

    def _send_and_wait(self, op, packet, deadline_ns, check_abort):
        """取消时通知子进程，仍在剩余时间内回收回执，避免误判已写入的动作。"""
        self.io.cancel.value = False
        try:
            self.pipe.send_bytes(packet)
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise RobotError(f"XHand owner unavailable during {op}") from exc
        cancelled = None
        while True:
            remaining = (deadline_ns - time.monotonic_ns()) / 1e9
            if self.pipe.poll(min(0.005, max(0, remaining))):
                return deadline_ns, cancelled
            if remaining <= 0:
                self._raise_timeout(op, cancelled)
            if check_abort is not None and cancelled is None:
                try:
                    check_abort()
                except OperationCancelled as exc:
                    self.io.cancel.value = True
                    cancelled = exc
                    deadline_ns = min(deadline_ns, time.monotonic_ns() + round(SHUTDOWN_TIMEOUT_S * 1e9))

    def _raise_timeout(self, op, cancelled):
        self.io.closing.value = True
        if op in POSITION_COMMANDS and self.send_started_ns:
            raise HandCommandUnconfirmed("XHand write attempted; acknowledgement missed deadline") from cancelled
        if cancelled is not None:
            raise cancelled
        if op in POSITION_COMMANDS:
            raise CommandExpired("XHand command expired before SDK submission")
        raise TimeoutError(f"XHand {op} acknowledgement timed out")

    def _exchange(self, op, packet, deadline_ns, check_abort, *, tor_max, writes):
        """在请求锁内核对回包和 SDK 记录。命令过期与通道失去同步分别处理。"""
        position = op in POSITION_COMMANDS
        if position:
            ctypes.memset(self.io.writes, 0, ctypes.sizeof(self.io.writes))
        reply = None
        try:
            try:
                deadline_ns, cancelled = self._send_and_wait(op, packet, deadline_ns, check_abort)
                reply = self._receive_reply(op)
            finally:
                if reply is None:
                    # 先阻止 Owner 开始下一次写入，再读取可能仍在变化的 SDK 记录。
                    self.io.closing.value = True
                if position:
                    code = reply[0] if reply is not None and reply[1] is None else None
                    confirmed = self._record_writes(tor_max, code, writes)
            result, error = reply
            now = time.monotonic_ns()
            if error is not None:
                # Owner 明确因超时拒绝，且本次没有 SDK 写入，停机仍可保持实测位置。
                rejected = op == "stream" and isinstance(error, CommandExpired) and not self.send_started_ns
                if now >= deadline_ns and not rejected:
                    self.io.closing.value = True
                raise error
            if position and not confirmed:
                self.io.closing.value = True
                raise HandCommandUnconfirmed(f"XHand {op} missing matching SDK reply")
            if now >= deadline_ns:
                # 当前动作必须中止。只为已核实且按期成功的写入保留停机保持通道。
                if op == "stream" and result == 0 and self._last_reply_ns < deadline_ns:
                    raise HandReplyLate(now, deadline_ns) from cancelled
                self._raise_timeout(op, cancelled)
            # 已确认的动作必须保留回执，调用方在记录提交后检查停止。
            if not position and check_abort is not None:
                if cancelled is not None:
                    raise cancelled
                check_abort()
            return result
        except BaseException as exc:
            if self.io.closing.value:
                self._fault = RobotError(f"XHand owner retired during {op}: {exc}")
                self._fault.__cause__ = exc
            if reply is None and op == "calibrate":
                self.tactile_reset_metadata = {"issue": "XHand tactile reset outcome unknown"}
                self.tactile_calibration_metadata = {
                    **self.tactile_calibration_metadata,
                    "calibrated": False,
                    "bias_applied": None,
                    "issue": f"XHand {op} acknowledgement missing",
                }
            raise

    def disconnect(self):
        self.io.closing.value = True
        errors: list[tuple[str, BaseException]] = []
        # spawn 失败时也要关闭句柄，只有启动过的进程才有退出码和断开回执。
        process = self.process if self.process and self.process.pid is not None else None
        if process is not None:
            # 先让 owner 自行断开。终端信号已屏蔽，超时后只剩强制退出。
            for stop in (None, process.kill):
                if not process.is_alive():
                    break
                if stop is not None:
                    stop()
                try:
                    process.join(SHUTDOWN_TIMEOUT_S)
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
                    error = RobotError(f"XHand owner exited ({process.exitcode}), SDK disconnect unconfirmed")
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
            raise OperationCancelled("XHand operation cancelled")

    return check
