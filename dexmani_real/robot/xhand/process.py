"""父进程独占手部命令通道，按实际 SDK 写入维护反馈和保持状态。"""

import ctypes
import pickle
import threading
import time
from multiprocessing.process import BaseProcess
from select import PIPE_BUF

import numpy as np

from dexmani_real.config.xhand import FEEDBACK_HZ, HandConfig
from dexmani_real.geometry.robot_model import XHAND_RATED_QPOS_MAX_RAD, XHAND_RATED_QPOS_MIN_RAD
from dexmani_real.robot.commands import (
    CommandExpired,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    HandWrite,
    OperationCancelled,
    RobotError,
)
from dexmani_real.robot.xhand.driver import CONNECT_TIMEOUT_S, SDKWrite, XHandCRC
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE, TACTILE_CHANNELS
from dexmani_real.robot.xhand.worker import POSITION_COMMANDS, run_hand
from dexmani_real.utils.ipc import SPAWN, SharedRing, start_worker
from dexmani_real.utils.log import raise_cleanup_errors
from dexmani_real.utils.timing import sample_is_fresh

STARTUP_TIMEOUT_S = CONNECT_TIMEOUT_S + 3.0  # Spawn/import and open precede driver discovery.
SHUTDOWN_TIMEOUT_S = 1.0
HOLD_FEEDBACK_MAX_AGE_S = 4 / FEEDBACK_HZ


class _HandIO:
    def __init__(self, cfg, motion):
        self.stop = motion.stop_signal if motion is not None else None
        self.emergency = motion.emergency_signal if motion is not None else None
        # 每次都消费整帧，沿用 SharedRing 的只读副本，无需在父进程逐字段重组。
        self.feedback = SharedRing([("frame", HAND_STATE_DTYPE, (1,))], 2)
        self.writes = SPAWN.RawArray(SDKWrite, cfg.crc_retries + 1)
        self.crc = SPAWN.RawValue(XHandCRC)
        self.ready = SPAWN.RawValue("b", False)  # Parent has copied the command-initializing sample.
        self.cancel = SPAWN.RawValue("b", False)
        self.closing = SPAWN.RawValue("b", False)


class XHandProcess:
    def __init__(self, cfg: HandConfig, *, tactile_channels=TACTILE_CHANNELS, defer_crc=True, timing=None, motion=None):
        self.cfg = cfg
        self.channels = tactile_channels
        self.defer_crc = defer_crc
        self.timing = timing
        self.io = _HandIO(cfg, motion)
        self.pipe, self.child_pipe = SPAWN.Pipe()
        self.process: BaseProcess | None = None
        self._rpc_lock = threading.Lock()
        self._request_id = 0
        self._fault: BaseException | None = None
        self._unconfirmed_writes = 0
        self._unconfirmed_ns = 0
        self._last_reply_ns = 0
        # 有未保持的目标时，沿用其输出上限。仅打开诊断设备不会产生保持请求。
        self.hold_tor_max: tuple[int, ...] | None = None
        self.feedback_timestamp_ns = 0  # 父进程实际消费的最后一帧，不能用未读取的最新时间续期。
        self.tactile_reset_metadata: dict[str, object] = {}
        self.tactile_calibration_metadata: dict[str, object] = {}

    @property
    def is_connected(self) -> bool:
        return (
            self.process is not None
            and self.process.is_alive()
            and bool(self.io.ready.value)
            and not self.io.closing.value
        )

    @property
    def is_closed(self):
        return self.process is None and self.pipe.closed

    @property
    def send_started_ns(self):
        return self.io.writes[0].started_ns

    @property
    def feedback_after_ns(self) -> int:
        """读 CRC 或写入未确认之后，必须消费新的关节查询。"""
        return max(self.io.crc.last_read_crc_ns, self._unconfirmed_ns)

    @property
    def crc_counts(self):
        return {**self.io.crc.counts(), "unconfirmed_writes": self._unconfirmed_writes}

    def check_error(self):
        if self._fault is not None:
            raise self._fault
        # 连接取消时尚未启动后台采样，关闭回执由 disconnect 读取。
        if self.io.closing.value and not self.io.ready.value:
            return
        # 已上报时保留 SDK 原因，尚未上报时也不能用旧反馈恢复运动。
        if self.process is not None and self._rpc_lock.acquire(False):
            try:
                if self.pipe.poll():
                    reply = self._receive_reply()
                    error = reply[1] if reply is not None else None
                    self._fault = error or RobotError(f"XHand owner exited unexpectedly ({self.process.exitcode})")
                    self.io.closing.value = True
                    raise self._fault
                if not self.process.is_alive():
                    raise RobotError(f"XHand owner exited ({self.process.exitcode})")
            finally:
                self._rpc_lock.release()
        if self.io.closing.value:
            raise RobotError("XHand owner closed to new requests")

    def connect(self, *, cancel_requested) -> np.ndarray:
        if self.process is not None or self.pipe.closed:
            raise RobotError("XHand process is single-use")
        deadline = time.monotonic_ns() + round(STARTUP_TIMEOUT_S * 1e9)
        self.process = SPAWN.Process(
            target=run_hand,
            args=(self.cfg, self.channels, self.defer_crc, self.io, self.child_pipe, self.timing),
            name="xhand-owner",
        )
        start_worker(self.process)
        self.child_pipe.close()
        try:
            sequence = self._rpc("connect", deadline, check_abort=_check_cancel(cancel_requested))
            initial = self.latest_feedback(minimum_sequence=sequence)
            self.io.ready.value = True
            return initial
        except BaseException:
            self.io.closing.value = True
            raise

    def latest_feedback(self, *, minimum_sequence: int = 1) -> np.ndarray:
        """SharedRing 已缓存只读帧。主动查询必须读到回执对应的序列或更新的帧。"""
        self.check_error()
        snapshot = self.io.feedback.read(minimum_sequence=minimum_sequence)
        if snapshot is None:
            raise FeedbackUnavailable("requested XHand feedback unavailable")
        frame = snapshot[0]["frame"]
        self.feedback_timestamp_ns = int(frame["timestamp_ns"][0])
        return frame

    def get_state(self, *, deadline_ns=None, check_abort=None) -> np.ndarray | None:
        if deadline_ns is None:
            deadline_ns = time.monotonic_ns() + round(self.cfg.feedback_max_age_s * 1e9)
        sequence = self._rpc("read", deadline_ns, check_abort=check_abort)
        return self.latest_feedback(minimum_sequence=sequence) if sequence is not None else None

    def submit(self, target: np.ndarray, *, feedback_timestamp_ns: int, deadline_ns: int, check_abort, writes) -> int:
        """Streaming submission also observes the arm's shared stop signal at SDK entry."""
        return self._rpc(
            "submit",
            deadline_ns,
            check_abort=check_abort,
            writes=writes,
            feedback_timestamp_ns=feedback_timestamp_ns,
            target=target,
            tor_max=self.cfg.tor_max,
        )

    def send_position(
        self, target: np.ndarray, *, tor_max: tuple[int, ...], feedback_timestamp_ns: int, deadline_ns: int, check_abort
    ) -> int:
        return self._rpc(
            "send_position",
            deadline_ns,
            check_abort=check_abort,
            feedback_timestamp_ns=feedback_timestamp_ns,
            target=target,
            tor_max=tor_max,
        )

    def hold(self, *, deadline_ns: int | None = None, check_abort=None, after_ns: int = 0) -> int | None:
        """按实测姿态保持。补读、写入和回执共用提交期限，停机保持只受反馈时效限制。"""
        tor_max = self.hold_tor_max or self.cfg.tor_max
        self.hold_tor_max = tor_max
        age = min(self.cfg.feedback_max_age_s, HOLD_FEEDBACK_MAX_AGE_S)

        def deadline(stamp_ns):
            expires = stamp_ns + int(age * 1e9)
            return expires if deadline_ns is None else min(expires, deadline_ns)

        sample = self.latest_feedback()[0]
        stamp = int(sample["timestamp_ns"])
        after_ns = max(after_ns, self._last_reply_ns, self.feedback_after_ns)
        now = time.monotonic_ns()
        if stamp <= after_ns or not sample_is_fresh(stamp, age, now):
            frame = self.get_state(deadline_ns=deadline(now), check_abort=check_abort)
            if frame is None:
                return None
            sample = frame[0]
            stamp = int(sample["timestamp_ns"])
            if stamp <= after_ns or not sample_is_fresh(stamp, age, time.monotonic_ns()):
                return None
        measured = sample["qpos"]
        if not np.isfinite(measured).all():  # clip 会把无穷值变成有效的限位目标。
            return None
        target = np.clip(measured, XHAND_RATED_QPOS_MIN_RAD, XHAND_RATED_QPOS_MAX_RAD)
        # 流式保持仍服从臂的停止信号，停机收尾时允许单独保持手部。
        code = self._rpc(
            "submit" if check_abort is not None else "hold",
            deadline(stamp),
            check_abort=check_abort,
            feedback_timestamp_ns=stamp,
            target=target,
            tor_max=tor_max,
        )
        self.hold_tor_max = None
        return code

    def calibrate_tactile(self, *, cancel_requested) -> bool:
        # Driver has separate pre/post sampling budgets; reset itself also calls the SDK.
        deadline = time.monotonic_ns() + round(3 * self.cfg.tactile_calibration_timeout_s * 1e9)
        return self._rpc("calibrate", deadline, check_abort=_check_cancel(cancel_requested))

    def device_info(self):
        return self._rpc("device_info", time.monotonic_ns() + round(CONNECT_TIMEOUT_S * 1e9))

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
        if not self._rpc_lock.acquire(False):
            raise RobotError("XHand request already in flight")
        try:
            if self.process is None or self.io.closing.value or (op != "connect" and not self.io.ready.value):
                raise RobotError("XHand owner unavailable")
            if check_abort is not None:
                check_abort()
            if time.monotonic_ns() >= deadline_ns:
                raise CommandExpired(f"XHand {op} expired before submission")
            self._request_id += 1
            packet = pickle.dumps((self._request_id, op, deadline_ns, args))
            # One small frame fits an empty local pipe even if the owner is stuck
            # in a read. An oversized caller payload must never block send().
            if len(packet) + 4 > PIPE_BUF:
                raise ValueError("XHand request exceeds fixed-size command payload")
            # 回执与共享写入槽属于同一请求。在释放锁前记下真实写入，包括未确认的尝试。
            motion = op in POSITION_COMMANDS
            if motion:
                ctypes.memset(self.io.writes, 0, ctypes.sizeof(self.io.writes))
            result = None
            try:
                result = self._exchange(op, packet, deadline_ns, check_abort)
                return result
            finally:
                if motion and self.send_started_ns:
                    self._record_writes(args["tor_max"], result, writes)
        finally:
            self._rpc_lock.release()

    def _record_writes(self, tor_max, code: int | None, writes: list[HandWrite] | None):
        self.hold_tor_max = tor_max
        if code is None:
            self._unconfirmed_writes += 1
            self._unconfirmed_ns = time.monotonic_ns()
        for slot in self.io.writes:
            if not slot.started_ns:
                break
            self._last_reply_ns = slot.reply_ns
            if writes is not None:
                writes.append(HandWrite(slot.reply_ns or None, slot.return_code if slot.reply_ns else None))

    def _exchange(self, op, packet, deadline_ns, check_abort):
        """此处起请求可能到达子进程。未收到对应回执时关闭通道，避免下次消费旧回执。"""
        motion = op in POSITION_COMMANDS
        self.io.cancel.value = False
        reply = None
        cancellation = None
        try:
            try:
                self.pipe.send_bytes(packet)
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise RobotError(f"XHand owner unavailable during {op}") from exc
            # 取消后仍需回收在途回执。已确认的动作必须保留其回执，调用方随后检查停止。
            while True:
                remaining = (deadline_ns - time.monotonic_ns()) / 1e9
                if self.pipe.poll(min(0.005, max(0, remaining))):
                    reply = self._receive_reply(op)
                    result, error = reply
                    late = time.monotonic_ns() >= deadline_ns
                    if error is not None:
                        if late:
                            self.io.closing.value = True
                        raise error
                    if late:
                        break
                    if not motion and check_abort is not None:
                        if cancellation is not None:
                            raise cancellation
                        check_abort()
                    return result
                if remaining <= 0:
                    break
                if check_abort is not None and cancellation is None:
                    try:
                        check_abort()
                    except OperationCancelled as exc:
                        self.io.cancel.value = True
                        cancellation = exc
                        deadline_ns = min(deadline_ns, time.monotonic_ns() + round(SHUTDOWN_TIMEOUT_S * 1e9))

            self.io.closing.value = True
            if motion and self.send_started_ns:
                raise HandCommandUnconfirmed("XHand write attempted; acknowledgement missed deadline") from cancellation
            if cancellation is not None:
                raise cancellation
            if motion:
                raise CommandExpired("XHand command expired before SDK submission")
            raise TimeoutError(f"XHand {op} acknowledgement timed out")
        except BaseException as exc:
            if reply is None or self.io.closing.value:
                self.io.closing.value = True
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
            # 先让 owner 自行断开。SIGTERM 已屏蔽，超时后只剩强制退出。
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
        if not self._rpc_lock.acquire(timeout=SHUTDOWN_TIMEOUT_S):
            raise TimeoutError("XHand RPC caller still owns the pipe during disconnect")
        try:
            if process is not None:
                closed = False
                while self.pipe.poll() and (reply := self._receive_reply()) is not None:
                    result, issue = reply
                    if isinstance(result, str) and result == "closed":
                        closed = True
                    if issue is not None:
                        errors.append(("disconnect" if closed else "owner", issue))
                if not errors and (process.exitcode != 0 or not closed):
                    errors.append(
                        (
                            "disconnect",
                            RobotError(f"XHand owner exited ({process.exitcode}); SDK disconnect unconfirmed"),
                        )
                    )
            if self.process is not None:
                self.process.close()
                self.process = None
            self.pipe.close()
            self.child_pipe.close()
        finally:
            self._rpc_lock.release()
        raise_cleanup_errors("XHand", errors)


def _check_cancel(cancel_requested):
    def check():
        if cancel_requested():
            raise OperationCancelled("XHand operation cancelled")

    return check
