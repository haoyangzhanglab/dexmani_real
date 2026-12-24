"""XHand 子进程独占 SDK，服务位置命令并定期采样。"""

import time

import numpy as np

from dexmani_real.configs.devices.xhand import FEEDBACK_PERIOD_NS
from dexmani_real.kinematics.robot_model import XHAND_RATED_LIMITS, validate_hand_feedback
from dexmani_real.robots import commands
from dexmani_real.robots.xhand import feedback
from dexmani_real.robots.xhand.protocol import HOLD_COMMANDS, POSITION_COMMANDS
from dexmani_real.robots.xhand.standstill import HandStandstillTracker
from dexmani_real.robots.xhand.tactile_calibration import calibrate_tactile
from dexmani_real.robots.xhand.xhand import XHand
from dexmani_real.utils.log import configure_logging
from dexmani_real.utils.timing import next_tick_ns


class XHandController:
    """与臂控制器一样，只有设备进程能更新采样时钟和反馈缓存。"""

    def __init__(self, hand: XHand):
        self.hand, self.io = hand, hand.io
        self.sample = np.zeros(1, dtype=feedback.HAND_STATE_DTYPE)[0]
        feedback.clear_tactile(self.sample)
        self.next_read_ns = 0
        self.standstill = HandStandstillTracker(hand.cfg)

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
            return None
        state.update_feedback(self.sample)
        recovery = self.io.safety.recovery_after_ns
        if recovery and state.overcurrent:
            # 人工恢复仍需连续无告警的停稳样本，普通离合与接管只检查实测运动。
            self.standstill.reset()
        elif recovery:
            self.standstill.observe(self.sample, after_ns=recovery, observed_ns=finished)
        self._publish_feedback()
        return self.sample

    def _publish_feedback(self):
        self.io.feedback.write(**{key: self.sample[key] for key in self.io.feedback.field_names})

    def hold(self, deadline_ns, check_abort, *, requested_ns=None):
        """保持只使用本进程的最新实测。过流停机或保持失败后须在稳定后重新按 B。"""
        hand, io = self.hand, self.io
        recovery = io.safety.recovery_after_ns
        sample = self._hold_feedback(deadline_ns, check_abort, recovery, requested_ns)
        stamp = int(sample["timestamp_ns"])
        # 保持只回到模型边界，不主动弯曲手指以进入流式指令范围。
        try:
            measured = validate_hand_feedback(sample["qpos"])
        except ValueError as exc:
            raise commands.FeedbackUnavailable(f"XHand 拒绝保持，{exc}") from exc
        target = np.clip(measured, *XHAND_RATED_LIMITS)
        io.hold_target[:] = target
        io.hold_feedback_ns.value = stamp
        code = hand.send_position(
            target,
            tor_max=hand.hold_tor_max,
            feedback_timestamp_ns=stamp,
            deadline_ns=min(deadline_ns, stamp + hand.cfg.hold_max_age_ns),
            check_abort=check_abort,
        )
        if requested_ns is not None and code == 0 and io.safety.recovery_after_ns == recovery:
            check_abort()
            io.safety.overcurrent_ns.value = 0
        return code

    def _hold_feedback(self, deadline_ns, check_abort, recovery_ns, requested_ns) -> np.void:
        """普通保持允许补读。保护恢复必须在人工请求之前已经观察到连续停稳。"""
        io, cfg = self.io, self.hand.cfg
        stamp = int(self.sample["timestamp_ns"])
        after = max(self.hand.last_write_ns, io.last_invalid_read_ns.value)
        now = time.monotonic_ns()
        fresh = (
            after < stamp <= now
            and max(now, io.next_send_ns.value) + cfg.submission_budget_ns < stamp + cfg.hold_max_age_ns
        )
        if recovery_ns or requested_ns is not None:
            if not (
                fresh
                and io.stop.is_set()
                and requested_ns is not None
                and 0 < recovery_ns < self.standstill.confirmed_ns <= requested_ns
            ):
                error = commands.HandOvercurrent if io.safety.overcurrent_ns.value else commands.FeedbackUnavailable
                raise error("XHand 尚未恢复稳定，检查设备后重新按 B")
            # 本次写入即使没有收到确认，下一次恢复也要重新观察停稳。
            self.standstill.reset()
            return self.sample
        if fresh:
            return self.sample

        # 补读和 CRC 重试都必须给后续保持写入留出一次收发的预算。
        read_by_ns = deadline_ns - cfg.submission_budget_ns
        sample = None
        for _ in range(1 + cfg.crc_retries):
            check_abort()
            if time.monotonic_ns() + cfg.submission_budget_ns >= read_by_ns:
                raise commands.CommandExpired("XHand hold needs time for both read and write")
            sample = self.read(deadline_ns=read_by_ns)
            if io.safety.overcurrent_ns.value:
                raise commands.HandOvercurrent("hand_overcurrent")
            if sample is not None:
                # 补读期间也可能丢帧。相同的时钟读数不能证明重试晚于最近一次无效查询。
                if int(sample["timestamp_ns"]) > max(after, io.last_invalid_read_ns.value):
                    return sample
                break
            if not self.hand.consecutive_read_crc:
                break
        if sample is None and 0 < stamp <= io.stream_gap_ns.value:
            raise commands.HandFeedbackGap("fresh XHand hold feedback pending after discarded read")
        raise commands.FeedbackUnavailable("fresh XHand hold feedback unavailable")

    def handle_request(self, op, deadline_ns, args):
        # 清理保持可跨过普通停止，所有写入都服从急停。HOME 的普通取消由父进程通知。
        io = self.io
        streaming = op in ("stream", "stream_hold")

        def cancelled():
            return io.cancel.value or io.closing.value or io.emergency.is_set() or (streaming and io.stop.is_set())

        def check_abort():
            if cancelled():
                raise commands.OperationCancelled("XHand operation cancelled")

        def lifecycle_cancelled():
            return cancelled() or time.monotonic_ns() >= deadline_ns

        if time.monotonic_ns() >= deadline_ns:
            raise commands.CommandExpired(f"XHand {op} expired before SDK entry")
        if op not in ("connect", "recover"):
            io.safety.require_ready()
        check_abort()
        if op in HOLD_COMMANDS:
            return self.hold(deadline_ns, check_abort, **args)
        if op in POSITION_COMMANDS:
            after = io.stream_gap_ns if op == "stream" else io.last_invalid_read_ns
            if args["feedback_timestamp_ns"] <= after.value:
                raise commands.FeedbackUnavailable("XHand write requires feedback newer than the last discarded read")
            return self.hand.send_position(**args, deadline_ns=deadline_ns, check_abort=check_abort)
        if op == "connect":
            state = self.hand.connect(cancel_requested=lifecycle_cancelled)
            state.update_feedback(self.sample)
            self.next_read_ns = state.timestamp_ns + FEEDBACK_PERIOD_NS
            self._publish_feedback()
            return None
        if op == "calibrate":
            feedback.clear_tactile(self.sample)
            self._publish_feedback()
            return calibrate_tactile(self.hand, cancel_requested=lifecycle_cancelled)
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
                result = error = None
                try:
                    self.hand.request_id, self.hand.operation = request_id, op
                    result = self.handle_request(op, deadline_ns, args)
                except Exception as exc:  # noqa: BLE001 -- 保留可传输的 SDK 异常给请求方。
                    error = exc
                finally:
                    self.hand.request_id = 0
                metadata = self.hand.calibration.metadata if op in ("calibrate", "connect") else None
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
            XHandController(hand).run(pipe)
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
