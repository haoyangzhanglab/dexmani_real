"""Single XHand SDK owner. Requests have one caller and one bounded acknowledgement."""

import ctypes
import logging
import multiprocessing as mp
import pickle
import threading
import time
from multiprocessing.process import BaseProcess
from select import PIPE_BUF

import numpy as np

from dexmani_real.config.xhand import HandConfig
from dexmani_real.ipc.ring import SharedRing
from dexmani_real.robot.commands import (
    CommandExpired,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    HandWrite,
    OperationCancelled,
    RobotError,
)
from dexmani_real.robot.model import XHAND_RATED_QPOS_MAX_RAD, XHAND_RATED_QPOS_MIN_RAD
from dexmani_real.robot.xhand.driver import (
    CONNECT_TIMEOUT_S,
    SDKWrite,
    XHand,
    XHandCRC,
)
from dexmani_real.robot.xhand.feedback import (
    FEEDBACK_PERIOD_NS,
    HAND_STATE_DTYPE,
    TACTILE_CHANNELS,
    XHandFeedback,
)
from dexmani_real.utils.log import configure_logging
from dexmani_real.utils.timing import next_tick_ns, optional_diagnostic, sample_is_fresh

logger = logging.getLogger(__name__)
STARTUP_TIMEOUT_S = CONNECT_TIMEOUT_S + 3.0  # Spawn/import and open precede driver discovery.
SHUTDOWN_TIMEOUT_S = 1.0
HOLD_FEEDBACK_MAX_AGE_S = 4 / 30


class _HandIO:
    def __init__(self, ctx, cfg, motion):
        self.stop = motion.stop_signal if motion is not None else None
        self.emergency = motion.emergency_signal if motion is not None else None
        self.feedback = SharedRing(ctx, HAND_STATE_DTYPE, 2)
        self.next_read_ns = ctx.RawValue("q", 0)
        self.writes = ctx.RawArray(SDKWrite, cfg.crc_retries + 1)
        self.crc = ctx.RawValue(XHandCRC)
        self.ready = ctx.RawValue("b", False)  # Parent has copied the command-initializing sample.
        self.cancel = ctx.RawValue("b", False)
        self.closing = ctx.RawValue("b", False)


def _run_hand(cfg, channels, defer_crc, io, pipe, timing):
    configure_logging()
    hand = XHand(cfg, tactile_channels=channels, crc=io.crc, write_slots=io.writes)
    cache = XHandFeedback()

    def cancelled():
        return (io.cancel.value or io.closing.value
                or (op in ("connect", "submit", "send_position", "calibrate", "reset")
                    and io.emergency is not None and io.emergency.is_set()))

    def check_abort():
        if cancelled() or (op == "submit" and io.stop is not None and io.stop.is_set()):
            raise OperationCancelled("XHand operation cancelled")

    def lifecycle_cancelled():
        return cancelled() or time.monotonic_ns() >= deadline_ns

    def publish():
        return io.feedback.write(**{name: cache.frame[name][0] for name in io.feedback.field_names})

    def read(*, deadline_ns=None, retry_crc):
        started = time.monotonic_ns()
        state = None
        try:
            state = hand.get_state(deadline_ns=deadline_ns, retry_crc=retry_crc)
        finally:
            finished = time.monotonic_ns()
            if defer_crc and 0 < io.crc.consecutive_read_crc <= cfg.crc_retries:
                io.next_read_ns.value = finished + round(cfg.crc_retry_interval_s * 1e9)
            elif io.next_read_ns.value <= finished:
                # Early explicit reads leave the next periodic slot in place.
                io.next_read_ns.value = next_tick_ns(io.next_read_ns.value or started, FEEDBACK_PERIOD_NS, finished)
            if timing is not None:
                with optional_diagnostic("XHand feedback timing"):
                    timing.write(timestamp_ns=started, finished_ns=finished, succeeded=state is not None,
                                 feedback_timestamp_ns=state.timestamp_ns if state is not None else 0)
        if state is not None:
            cache.consume(state)
            return publish()
        return None

    try:
        while not io.closing.value:
            timeout = max(0, io.next_read_ns.value - time.monotonic_ns()) / 1e9 if io.ready.value else 0.005
            if pipe.poll(min(timeout, FEEDBACK_PERIOD_NS / 1e9)):
                try:
                    request_id, op, deadline_ns, args = pipe.recv()
                except EOFError:
                    pipe.close()
                    return
                result = error = metadata = None
                try:
                    if time.monotonic_ns() >= deadline_ns:
                        raise CommandExpired(f"XHand {op} expired before SDK entry")
                    check_abort()
                    if op in ("calibrate", "reset"):
                        cache.clear_tactile()
                        publish()
                    if op == "connect":
                        state = hand.connect(cancel_requested=lifecycle_cancelled)
                        cache.consume(state)
                        result = publish()
                        io.next_read_ns.value = state.timestamp_ns + FEEDBACK_PERIOD_NS
                    elif op in ("submit", "send_position", "hold"):
                        result = hand.send_position(**args, deadline_ns=deadline_ns, check_abort=check_abort)
                    elif op == "read":
                        result = read(**args, deadline_ns=deadline_ns)
                    elif op == "device_info":
                        result = hand.device_info()
                    elif op == "reset":
                        result = hand.reset_tactile_sensors(cancel_requested=lifecycle_cancelled)
                    elif op == "calibrate":
                        result = hand.calibrate_tactile(**args, cancel_requested=lifecycle_cancelled)
                    else:
                        raise ValueError(f"unknown XHand operation {op!r}")
                except Exception as exc:  # noqa: BLE001 -- Return the original SDK exception to its caller.
                    error = exc
                if op in ("calibrate", "reset", "connect"):
                    metadata = hand.tactile_reset_metadata, hand.tactile_calibration_metadata
                pipe.send((request_id, result, error, metadata))
                if op == "connect" and error is not None:
                    return
            # At most one command before servicing a due feedback read.
            if io.ready.value and not io.closing.value and time.monotonic_ns() >= io.next_read_ns.value:
                read(retry_crc=not defer_crc)
    except Exception as exc:  # noqa: BLE001 -- Periodic feedback faults have no requesting caller.
        pipe.send((None, None, exc, None))
    finally:
        try:
            hand.disconnect()
        except Exception as exc:
            if pipe.closed:
                raise
            pipe.send((None, "closed", exc, None))
        else:
            if not pipe.closed:
                pipe.send((None, "closed", None, None))
        finally:
            pipe.close()


class XHandProcess:
    def __init__(
        self, cfg: HandConfig, *, tactile_channels=TACTILE_CHANNELS, defer_crc=True, timing=None, motion=None,
    ):
        self.cfg = cfg
        self.channels = tactile_channels
        self.defer_crc = defer_crc
        self.timing = timing
        self.ctx = mp.get_context("spawn")
        self.io = _HandIO(self.ctx, cfg, motion)
        self.pipe, self.child_pipe = self.ctx.Pipe()
        self.process: BaseProcess | None = None
        self._rpc_lock = threading.Lock()
        self._request_id = 0
        self._fault: BaseException | None = None
        self._unconfirmed_writes = 0
        self._sequence = 0
        self._frame: np.ndarray | None = None
        self.tactile_reset_metadata: dict[str, object] = {}
        self.tactile_calibration_metadata: dict[str, object] = {}

    @property
    def is_connected(self) -> bool:
        return (self.process is not None and self.process.is_alive() and bool(self.io.ready.value)
                and not self.io.closing.value)

    @property
    def is_closed(self):
        return self.process is None and self.pipe.closed

    @property
    def feedback_next_ns(self):
        return self.io.next_read_ns.value

    @property
    def send_started_ns(self):
        return self.io.writes[0].started_ns

    @property
    def hold_feedback_max_age_s(self):
        return min(self.cfg.feedback_max_age_s, HOLD_FEEDBACK_MAX_AGE_S)

    @property
    def crc_counts(self):
        return {**self.io.crc.counts(), "unconfirmed_writes": self._unconfirmed_writes}

    @property
    def last_read_crc_ns(self) -> int:
        return self.io.crc.last_read_crc_ns

    def check_error(self):
        if self._fault is not None:
            raise self._fault
        if self.io.closing.value:
            raise RobotError("XHand owner closed to new requests")
        if self.process is None or not self._rpc_lock.acquire(False):
            return
        try:
            if self.pipe.poll():
                try:
                    _, _, error, _ = self.pipe.recv()
                except (EOFError, ConnectionResetError):
                    error = None
                self._fault = error or RobotError(f"XHand owner exited unexpectedly ({self.process.exitcode})")
                self.io.closing.value = True
                raise self._fault
            if not self.process.is_alive():
                raise RobotError(f"XHand owner exited ({self.process.exitcode})")
        finally:
            self._rpc_lock.release()

    def connect(self, *, cancel_requested=lambda: False) -> np.ndarray:
        if self.process is not None or self.pipe.closed:
            raise RobotError("XHand process is single-use")
        deadline = time.monotonic_ns() + round(STARTUP_TIMEOUT_S * 1e9)
        self.process = self.ctx.Process(
            target=_run_hand, args=(self.cfg, self.channels, self.defer_crc, self.io, self.child_pipe, self.timing),
            name="xhand-owner",
        )
        self.process.start()
        self.child_pipe.close()
        try:
            sequence = self._rpc("connect", deadline, check_abort=_check_cancel(cancel_requested))
            initial = self.latest_feedback(minimum_sequence=sequence)
            self.io.ready.value = True
            return initial
        except BaseException:
            self.io.closing.value = True
            raise

    @property
    def feedback_timestamp_ns(self) -> int:
        return int(self._frame["timestamp_ns"][0]) if self._frame is not None else 0

    def latest_feedback(self, *, minimum_sequence: int = 1) -> np.ndarray:
        """Read a shared snapshot. An explicit refresh must see the acknowledged sequence."""
        self.check_error()
        if self.io.feedback.latest_sequence != self._sequence:
            snapshot = self.io.feedback.read()
            if snapshot is not None and snapshot[1] != self._sequence:
                fields, self._sequence = snapshot
                frame = np.empty(1, dtype=HAND_STATE_DTYPE)
                for name, value in fields.items():
                    frame[name] = value
                frame.flags.writeable = False
                self._frame = frame
        if self._frame is None or self._sequence < minimum_sequence:
            raise FeedbackUnavailable("requested XHand feedback unavailable")
        return self._frame

    def get_state(self, *, deadline_ns=None, retry_crc=True, check_abort=None) -> np.ndarray | None:
        if deadline_ns is None:
            deadline_ns = time.monotonic_ns() + round(self.cfg.feedback_max_age_s * 1e9)
        sequence = self._rpc("read", deadline_ns, check_abort=check_abort, retry_crc=retry_crc)
        return self.latest_feedback(minimum_sequence=sequence) if sequence is not None else None

    def submit(self, target: np.ndarray, *, feedback_timestamp_ns: int, deadline_ns: int, check_abort, writes) -> int:
        """Streaming submission also observes the arm's shared stop signal at SDK entry."""
        return self._rpc("submit", deadline_ns, check_abort=check_abort, writes=writes,
                         feedback_timestamp_ns=feedback_timestamp_ns, target=target, tor_max=self.cfg.tor_max)

    def send_position(
        self, target: np.ndarray, *, tor_max: tuple[int, ...], feedback_timestamp_ns: int,
        deadline_ns: int, check_abort=None, writes=None,
    ) -> int:
        return self._rpc("send_position", deadline_ns, check_abort=check_abort, writes=writes,
                         feedback_timestamp_ns=feedback_timestamp_ns, target=target, tor_max=tor_max)

    def hold(self, sample: np.void, *, tor_max: tuple[int, ...], check_abort=None, writes=None) -> bool:
        """从同一实测帧取得保持位置和写入期限。"""
        stamp = int(sample["timestamp_ns"])
        age = self.hold_feedback_max_age_s
        if not sample_is_fresh(stamp, age, time.monotonic_ns()):
            return False
        measured = sample["qpos"]
        if not np.isfinite(measured).all():  # clip 会把无穷值变成有效的限位目标。
            return False
        target = np.clip(measured, XHAND_RATED_QPOS_MIN_RAD, XHAND_RATED_QPOS_MAX_RAD)
        # A streaming hold observes the arm stop signal. Cleanup holds run after stop.
        self._rpc("submit" if check_abort is not None else "hold", stamp + int(age * 1e9),
                  check_abort=check_abort, writes=writes, feedback_timestamp_ns=stamp, target=target, tor_max=tor_max)
        return True

    def reset_tactile_sensors(self, *, cancel_requested=lambda: False):
        return self._rpc("reset", time.monotonic_ns() + round(self.cfg.tactile_calibration_timeout_s * 1e9),
                         check_abort=_check_cancel(cancel_requested))

    def calibrate_tactile(self, *, no_contact, cancel_requested=lambda: False):
        # Driver has separate pre/post sampling budgets; reset itself also calls the SDK.
        deadline = time.monotonic_ns() + round(3 * self.cfg.tactile_calibration_timeout_s * 1e9)
        return self._rpc("calibrate", deadline, check_abort=_check_cancel(cancel_requested), no_contact=no_contact)

    def device_info(self):
        return self._rpc("device_info", time.monotonic_ns() + round(CONNECT_TIMEOUT_S * 1e9))

    def _rpc(self, op, deadline_ns, *, check_abort=None, writes=None, **args):
        self.check_error()
        if not self._rpc_lock.acquire(False):
            raise RobotError("XHand request already in flight")
        motion = op in ("submit", "send_position", "hold")
        submitted = received = False
        cancellation = None
        try:
            if self.process is None or self.io.closing.value or (op != "connect" and not self.is_connected):
                raise RobotError("XHand owner unavailable")
            if check_abort is not None:
                check_abort()
            if time.monotonic_ns() >= deadline_ns:
                raise CommandExpired(f"XHand {op} expired before submission")
            if motion:
                ctypes.memset(self.io.writes, 0, ctypes.sizeof(self.io.writes))
            self._request_id += 1
            packet = pickle.dumps((self._request_id, op, deadline_ns, args))
            # One small frame fits an empty local pipe even if the owner is stuck
            # in a read. An oversized caller payload must never block send().
            if len(packet) + 4 > PIPE_BUF:
                raise ValueError("XHand request exceeds fixed-size command payload")
            self.io.cancel.value = False
            submitted = True
            try:
                self.pipe.send_bytes(packet)
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise RobotError(f"XHand owner unavailable during {op}") from exc
            while True:
                remaining = (deadline_ns - time.monotonic_ns()) / 1e9
                if self.pipe.poll(min(0.005, max(0, remaining))):
                    try:
                        reply_id, result, error, metadata = self.pipe.recv()
                    except (EOFError, ConnectionResetError) as exc:
                        message = f"XHand owner exited during {op} (exitcode={self.process.exitcode})"
                        if motion and self.io.writes[0].started_ns:
                            raise HandCommandUnconfirmed(message) from exc
                        raise RobotError(message) from exc
                    if reply_id is None and error is not None:
                        raise error
                    if reply_id != self._request_id:
                        message = f"unexpected XHand reply {reply_id}, expected {self._request_id}"
                        if motion and self.io.writes[0].started_ns:
                            raise HandCommandUnconfirmed(message)
                        raise RobotError(message)
                    received = True
                    if metadata is not None:
                        self.tactile_reset_metadata, self.tactile_calibration_metadata = metadata
                    if error is not None:
                        if time.monotonic_ns() >= deadline_ns:
                            self.io.closing.value = True
                        raise error
                    if time.monotonic_ns() < deadline_ns:
                        if not motion and check_abort is not None:
                            if cancellation is not None:
                                raise cancellation
                            check_abort()
                        return result
                    break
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
            if motion and self.io.writes[0].started_ns:
                raise HandCommandUnconfirmed("XHand write attempted; acknowledgement missed deadline") from cancellation
            if cancellation is not None:
                raise cancellation
            if motion:
                raise CommandExpired("XHand command expired before SDK submission")
            raise TimeoutError(f"XHand {op} acknowledgement timed out")
        except BaseException as exc:
            if submitted and motion and self.io.writes[0].started_ns:
                self._unconfirmed_writes += 1
            if submitted and (not received or self.io.closing.value):
                self.io.closing.value = True
                self._fault = RobotError(f"XHand owner retired during {op}: {exc}")
                self._fault.__cause__ = exc
            raise
        finally:
            if submitted and not received and op in ("calibrate", "reset"):
                self.tactile_reset_metadata = {"issue": "XHand tactile reset outcome unknown"}
                self.tactile_calibration_metadata = {
                    **self.tactile_calibration_metadata, "calibrated": False, "bias_applied": None,
                    "issue": f"XHand {op} acknowledgement missing",
                }
            if submitted and writes is not None:
                for slot in self.io.writes:
                    if slot.started_ns:
                        reply = slot.reply_ns
                        writes.append(HandWrite(reply or None, slot.return_code if reply else None))
            self._rpc_lock.release()

    def disconnect(self):
        self.io.closing.value = True
        process = self.process
        error: BaseException | None = None
        if process is not None and process.pid is not None:
            for stop in (None, process.terminate, process.kill):
                if not process.is_alive():
                    break
                if stop is not None:
                    stop()
                try:
                    process.join(SHUTDOWN_TIMEOUT_S)
                except KeyboardInterrupt as exc:
                    error = exc
            if process.is_alive():
                raise TimeoutError("XHand owner still alive; disconnect unresolved")
        if not self._rpc_lock.acquire(timeout=SHUTDOWN_TIMEOUT_S):
            raise TimeoutError("XHand RPC caller still owns the pipe during disconnect")
        try:
            if process is not None and process.pid is not None:
                closed = False
                while self.pipe.poll():
                    try:
                        _, result, issue, metadata = self.pipe.recv()
                    except (EOFError, ConnectionResetError):
                        break
                    if isinstance(result, str) and result == "closed":
                        closed = True
                    if metadata is not None:
                        self.tactile_reset_metadata, self.tactile_calibration_metadata = metadata
                    if issue is not None:
                        if error is not None:
                            logger.error("Additional XHand owner error: %s", error)
                        error = issue
                if error is None and (process.exitcode != 0 or not closed):
                    error = RobotError(f"XHand owner exited ({process.exitcode}); SDK disconnect unconfirmed")
            if process is not None:
                process.close()
            self.process = None
            self.pipe.close()
            self.child_pipe.close()
        finally:
            self._rpc_lock.release()
        if error is not None:
            raise error


def _check_cancel(cancel_requested):
    def check():
        if cancel_requested():
            raise OperationCancelled("XHand operation cancelled")
    return check
