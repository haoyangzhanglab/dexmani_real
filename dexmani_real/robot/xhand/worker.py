"""XHand 子进程独占 SDK，服务位置命令并定期采样。"""

import time

from dexmani_real.config.xhand import FEEDBACK_PERIOD_NS
from dexmani_real.robot.commands import CommandExpired, OperationCancelled
from dexmani_real.robot.xhand.driver import XHand
from dexmani_real.robot.xhand.feedback import XHandFeedback
from dexmani_real.utils.log import configure_logging
from dexmani_real.utils.timing import next_tick_ns, optional_diagnostic

POSITION_COMMANDS = ("submit", "send_position", "hold")


def run_hand(cfg, channels, defer_crc, io, pipe, timing):
    configure_logging()
    hand = XHand(cfg, tactile_channels=channels, crc=io.crc, write_slots=io.writes)
    cache = XHandFeedback()
    next_read_ns = 0

    def read(*, deadline_ns=None, retry_crc):
        nonlocal next_read_ns
        started = time.monotonic_ns()
        state = None
        try:
            state = hand.get_state(deadline_ns=deadline_ns, retry_crc=retry_crc)
        finally:
            finished = time.monotonic_ns()
            if defer_crc and 0 < io.crc.consecutive_read_crc <= cfg.crc_retries:
                next_read_ns = finished + round(cfg.crc_retry_interval_s * 1e9)
            elif next_read_ns <= finished:
                # 提前的主动查询不改变下一次周期采样时间。
                next_read_ns = next_tick_ns(next_read_ns or started, FEEDBACK_PERIOD_NS, finished)
            if timing is not None:
                with optional_diagnostic("XHand feedback timing"):
                    timing.write(
                        timestamp_ns=started,
                        finished_ns=finished,
                        succeeded=state is not None,
                        feedback_timestamp_ns=state.timestamp_ns if state is not None else 0,
                    )
        if state is not None:
            cache.consume(state)
            return io.feedback.write(frame=cache.frame)
        return None

    def handle_request(op, deadline_ns, args):
        nonlocal next_read_ns
        # 清理 HOLD 允许在停机后发送。HOME 的普通取消由父进程通知。
        stop = io.stop if op == "submit" else None
        emergency = io.emergency if op in ("connect", "calibrate", "submit", "send_position") else None

        def cancelled():
            return (
                io.cancel.value
                or io.closing.value
                or (emergency is not None and emergency.is_set())
                or (stop is not None and stop.is_set())
            )

        def check_abort():
            if cancelled():
                raise OperationCancelled("XHand operation cancelled")

        def lifecycle_cancelled():
            return cancelled() or time.monotonic_ns() >= deadline_ns

        if time.monotonic_ns() >= deadline_ns:
            raise CommandExpired(f"XHand {op} expired before SDK entry")
        check_abort()
        if op in POSITION_COMMANDS:
            return hand.send_position(**args, deadline_ns=deadline_ns, check_abort=check_abort)
        if op == "read":
            return read(retry_crc=True, deadline_ns=deadline_ns)
        if op == "connect":
            state = hand.connect(cancel_requested=lifecycle_cancelled)
            cache.consume(state)
            next_read_ns = state.timestamp_ns + FEEDBACK_PERIOD_NS
            return io.feedback.write(frame=cache.frame)
        if op == "calibrate":
            cache.clear_tactile()
            io.feedback.write(frame=cache.frame)
            return hand.calibrate_tactile(cancel_requested=lifecycle_cancelled)
        if op == "device_info":
            return hand.device_info()
        raise ValueError(f"unknown XHand operation {op!r}")

    try:
        while not io.closing.value:
            timeout = max(0, next_read_ns - time.monotonic_ns()) / 1e9 if io.ready.value else 0.005
            if pipe.poll(min(timeout, FEEDBACK_PERIOD_NS / 1e9)):
                try:
                    request_id, op, deadline_ns, args = pipe.recv()
                except EOFError:
                    pipe.close()
                    return
                result = error = metadata = None
                try:
                    result = handle_request(op, deadline_ns, args)
                except Exception as exc:  # noqa: BLE001 -- Return the original SDK exception to its caller.
                    error = exc
                if op in ("calibrate", "connect"):
                    metadata = hand.tactile_reset_metadata, hand.tactile_calibration_metadata
                pipe.send((request_id, result, error, metadata))
                if op == "connect" and error is not None:
                    return
            # 每次最多处理一个请求，避免连续命令挤占到期的反馈采样。
            if io.ready.value and not io.closing.value and time.monotonic_ns() >= next_read_ns:
                read(retry_crc=not defer_crc)
    except Exception as exc:  # noqa: BLE001 -- Periodic feedback faults have no requesting caller.
        # 臂恢复时会清除普通停止信号，先永久拒绝新请求。
        io.closing.value = True
        if io.stop is not None:
            io.stop.set()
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
