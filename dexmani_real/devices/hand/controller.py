"""XHand 子进程独占 SDK，服务位置命令并定期采样。"""

import time

import numpy as np

from dexmani_real.configs.xhand import FEEDBACK_PERIOD_NS
from dexmani_real.devices.commands import (
    CommandExpired,
    FeedbackUnavailable,
    HandFeedbackGap,
    HandOvercurrent,
    OperationCancelled,
)
from dexmani_real.devices.hand.feedback import XHandFeedback
from dexmani_real.devices.hand.standstill import HandStandstillTracker
from dexmani_real.devices.hand.xhand import XHand
from dexmani_real.geometry.robot_model import XHAND_RATED_LIMITS, validate_hand_feedback
from dexmani_real.utils.log import configure_logging
from dexmani_real.utils.timing import next_tick_ns

HOLD_COMMANDS = ("hold", "stream_hold", "recover")
POSITION_COMMANDS = ("stream", "direct", *HOLD_COMMANDS)


class HandController:
    """与臂控制器一样，只有设备进程能更新采样时钟和反馈缓存。"""

    def __init__(self, hand: XHand):
        self.hand, self.io = hand, hand.io
        self.cache = XHandFeedback()
        self.next_read_ns = 0
        self.standstill = HandStandstillTracker(hand.cfg)
        self.stable_since_ns = 0

    def read(self, *, deadline_ns=None):
        started = time.monotonic_ns()
        self.io.read_due_ns.value = started + self.hand.cfg.submission_budget_ns
        try:
            state = self.hand.get_state(deadline_ns=deadline_ns)
        finally:
            self.io.read_due_ns.value = 0
        finished = time.monotonic_ns()
        if self.next_read_ns <= finished:
            self.next_read_ns = next_tick_ns(self.next_read_ns or started, FEEDBACK_PERIOD_NS, finished)
        if state is None:
            self.standstill.reset()
            self.stable_since_ns = 0
            return None
        self.cache.consume(state)
        recovery = self.io.recovery_after_ns
        if recovery and state.overcurrent:
            # 人工恢复仍需连续无告警的停稳样本，普通离合与接管只检查实测运动。
            self.standstill.reset()
            self.stable_since_ns = 0
        elif recovery:
            stable = self.standstill.observe(self.cache.frame[0], after_ns=recovery, observed_ns=finished)
            self.stable_since_ns = (self.stable_since_ns or finished) if stable else 0
        self._publish_feedback()
        return self.cache.frame[0]

    def _publish_feedback(self):
        row = self.cache.frame[0]
        self.io.feedback.write(**{key: row[key] for key in self.io.feedback.field_names})

    def hold(self, deadline_ns, check_abort, *, requested_ns=None):
        """保持只使用本进程的最新实测。过流停机或保持失败后须在稳定后重新按 B。"""
        hand, io = self.hand, self.io
        cfg = hand.cfg
        sample = self.cache.frame[0]
        recovery = io.recovery_after_ns
        stamp = int(sample["timestamp_ns"])
        after = max(hand.last_write_ns, io.last_invalid_read_ns.value)
        now = time.monotonic_ns()
        fresh = (
            after < stamp <= now
            and max(now, io.next_send_ns.value) + cfg.submission_budget_ns < stamp + cfg.hold_max_age_ns
        )
        if recovery or requested_ns is not None:
            if not (
                fresh
                and io.stop.is_set()
                and requested_ns is not None
                and 0 < recovery < self.stable_since_ns <= requested_ns
            ):
                error = HandOvercurrent if io.overcurrent_ns.value else FeedbackUnavailable
                raise error("XHand 尚未恢复稳定，检查设备后重新按 B")
            # 本次写入未确认时也要重新观察停稳。
            self.standstill.reset()
            self.stable_since_ns = 0
        elif not fresh:
            for _ in range(1 + cfg.crc_retries):
                check_abort()
                if time.monotonic_ns() + 2 * cfg.submission_budget_ns >= deadline_ns:
                    raise CommandExpired("XHand hold needs time for both read and write")
                sample = self.read(deadline_ns=deadline_ns - cfg.submission_budget_ns)
                if io.overcurrent_ns.value:
                    raise HandOvercurrent("hand_overcurrent")
                if sample is not None or not hand.consecutive_read_crc:
                    break
            if sample is None and 0 < stamp <= io.stream_gap_ns.value:
                raise HandFeedbackGap("fresh XHand hold feedback pending after discarded read")
            if sample is None or int(sample["timestamp_ns"]) <= after:
                raise FeedbackUnavailable("fresh XHand hold feedback unavailable")
            stamp = int(sample["timestamp_ns"])

        # 保持只回到模型边界，不主动弯曲手指以进入流式指令范围。
        try:
            measured = validate_hand_feedback(sample["qpos"])
        except ValueError as exc:
            raise FeedbackUnavailable(f"XHand 拒绝保持，{exc}") from exc
        target = np.clip(measured, *XHAND_RATED_LIMITS)
        io.hold_target[:] = target
        io.hold_feedback_ns.value = stamp
        code = hand.send_position(
            target,
            tor_max=hand.hold_tor_max,
            feedback_timestamp_ns=stamp,
            deadline_ns=min(deadline_ns, stamp + cfg.hold_max_age_ns),
            check_abort=check_abort,
        )
        if requested_ns is not None and code == 0 and io.recovery_after_ns == recovery:
            check_abort()
            io.overcurrent_ns.value = 0
        return code

    def handle_request(self, op, deadline_ns, args):
        # 清理保持可跨过普通停止，所有写入都服从急停。HOME 的普通取消由父进程通知。
        io = self.io
        streaming = op in ("stream", "stream_hold")

        def cancelled():
            return (
                io.cancel.value
                or io.closing.value
                or (io.emergency is not None and io.emergency.is_set())
                or (streaming and io.stop.is_set())
            )

        def check_abort():
            if cancelled():
                raise OperationCancelled("XHand operation cancelled")

        def lifecycle_cancelled():
            return cancelled() or time.monotonic_ns() >= deadline_ns

        if time.monotonic_ns() >= deadline_ns:
            raise CommandExpired(f"XHand {op} expired before SDK entry")
        if op not in ("connect", "recover"):
            if io.overcurrent_ns.value:
                raise HandOvercurrent("hand_overcurrent")
            if io.hold_failed_ns.value:
                raise FeedbackUnavailable("XHand 保持失败，待命时需重新按 B")
        check_abort()
        if op in HOLD_COMMANDS:
            return self.hold(deadline_ns, check_abort, **args)
        if op in POSITION_COMMANDS:
            after = io.stream_gap_ns if op == "stream" else io.last_invalid_read_ns
            if args["feedback_timestamp_ns"] <= after.value:
                raise FeedbackUnavailable("XHand write requires feedback newer than the last discarded read")
            return self.hand.send_position(**args, deadline_ns=deadline_ns, check_abort=check_abort)
        if op == "connect":
            state = self.hand.connect(cancel_requested=lifecycle_cancelled)
            self.cache.consume(state)
            self.next_read_ns = state.timestamp_ns + FEEDBACK_PERIOD_NS
            self._publish_feedback()
            return None
        if op == "calibrate":
            self.cache.clear_tactile()
            self._publish_feedback()
            return self.hand.calibrate_tactile(cancel_requested=lifecycle_cancelled)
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
                self.read()


def run_hand(cfg, channels, io, pipe):
    configure_logging()
    hand = XHand(cfg, tactile_channels=channels, io=io)
    with pipe:
        try:
            HandController(hand).run(pipe)
        except BaseException as exc:  # noqa: BLE001 -- owner 异常退出时必须通知臂停止。
            # 臂恢复时会清除普通停止信号，先永久拒绝新请求。
            io.closing.value = True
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
