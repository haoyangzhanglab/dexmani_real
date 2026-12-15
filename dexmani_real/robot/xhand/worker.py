"""XHand 子进程独占 SDK，服务位置命令并定期采样。"""

import time

from dexmani_real.config.xhand import FEEDBACK_PERIOD_NS
from dexmani_real.robot.commands import CommandExpired, OperationCancelled
from dexmani_real.robot.xhand.driver import XHand
from dexmani_real.robot.xhand.feedback import XHandFeedback
from dexmani_real.utils.log import configure_logging
from dexmani_real.utils.timing import next_tick_ns

POSITION_COMMANDS = ("stream", "direct", "hold")


class HandController:
    """与臂控制器一样，只有设备进程能更新采样时钟和反馈缓存。"""

    def __init__(self, hand: XHand, io, *, defer_crc):
        self.hand, self.io = hand, io
        self.defer_crc = defer_crc
        self.cache = XHandFeedback()
        self.next_read_ns = 0

    def read(self, *, deadline_ns=None, retry_crc):
        started = time.monotonic_ns()
        try:
            state = self.hand.get_state(deadline_ns=deadline_ns, retry_crc=retry_crc)
        finally:
            finished = time.monotonic_ns()
            cfg = self.hand.cfg
            if self.defer_crc and 0 < self.io.crc.consecutive_read_crc <= cfg.crc_retries:
                self.next_read_ns = finished + round(cfg.crc_retry_interval_s * 1e9)
            elif self.next_read_ns <= finished:
                # 提前的主动查询不改变下一次周期采样时间。
                self.next_read_ns = next_tick_ns(self.next_read_ns or started, FEEDBACK_PERIOD_NS, finished)
        if state is None:
            return None
        self.cache.consume(state)
        return self.io.feedback.write(frame=self.cache.frame)

    def handle_request(self, op, deadline_ns, args):
        # 清理 HOLD 允许在停机后发送。HOME 的普通取消由父进程通知。
        io = self.io
        stop = io.stop if op == "stream" else None
        emergency = io.emergency if op in ("connect", "calibrate", "stream", "direct") else None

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
            return self.hand.send_position(**args, deadline_ns=deadline_ns, check_abort=check_abort)
        if op == "read":
            return self.read(retry_crc=True, deadline_ns=deadline_ns)
        if op == "connect":
            state = self.hand.connect(cancel_requested=lifecycle_cancelled)
            self.cache.consume(state)
            self.next_read_ns = state.timestamp_ns + FEEDBACK_PERIOD_NS
            return io.feedback.write(frame=self.cache.frame)
        if op == "calibrate":
            self.cache.clear_tactile()
            io.feedback.write(frame=self.cache.frame)
            return self.hand.calibrate_tactile(cancel_requested=lifecycle_cancelled)
        if op == "device_info":
            return self.hand.device_info()
        raise ValueError(f"unknown XHand operation {op!r}")

    def run(self, pipe):
        io = self.io
        while not io.closing.value:
            timeout = max(0, self.next_read_ns - time.monotonic_ns()) / 1e9 if io.ready.value else 0.005
            if pipe.poll(min(timeout, FEEDBACK_PERIOD_NS / 1e9)):
                try:
                    request_id, op, deadline_ns, args = pipe.recv()
                except EOFError:
                    pipe.close()
                    return
                result = error = metadata = None
                try:
                    result = self.handle_request(op, deadline_ns, args)
                except Exception as exc:  # noqa: BLE001 -- 保留可传输的 SDK 异常给请求方。
                    error = exc
                if op in ("calibrate", "connect"):
                    metadata = self.hand.tactile_reset_metadata, self.hand.tactile_calibration_metadata
                pipe.send((request_id, result, error, metadata))
                if op == "connect" and error is not None:
                    return
            # 每次最多处理一个请求，避免连续命令挤占到期的反馈采样。
            if io.ready.value and not io.closing.value and time.monotonic_ns() >= self.next_read_ns:
                self.read(retry_crc=not self.defer_crc)


def run_hand(cfg, channels, defer_crc, io, pipe):
    configure_logging()
    hand = XHand(cfg, tactile_channels=channels, crc=io.crc, write_slots=io.writes)
    with pipe:
        try:
            HandController(hand, io, defer_crc=defer_crc).run(pipe)
        except Exception as exc:  # noqa: BLE001 -- 后台反馈故障没有请求方。
            # 臂恢复时会清除普通停止信号，先永久拒绝新请求。
            io.closing.value = True
            if io.stop is not None:
                io.stop.set()
            pipe.send((None, None, exc, None))
        finally:
            error = None
            try:
                hand.disconnect()
            except Exception as exc:
                if pipe.closed:
                    raise
                error = exc
            if not pipe.closed:
                pipe.send((None, "closed", error, None))
