"""XHand 子进程独占 SDK，服务位置命令并定期采样。"""

import time
import numpy as np
from dexmani_real.configs.real import FEEDBACK_PERIOD_NS
from dexmani_real.kinematics.robot_model import XHAND_RATED_LIMITS, validate_hand_feedback
from dexmani_real.robots import commands
from dexmani_real.robots.xhand import feedback
from dexmani_real.robots.xhand.protocol import HOLD_COMMANDS
from dexmani_real.robots.xhand.tactile_calibration import calibrate_tactile
from dexmani_real.robots.xhand.xhand import XHand
from dexmani_real.utils import configure_logging, next_tick_ns, reject_if

HAND_HOME_OUTPUT_LIMIT = 150

class XHandController:
    def __init__(self, hand: XHand):
        self.hand, self.io = hand, hand.io
        self.home_tor_max = tuple(min(limit, HAND_HOME_OUTPUT_LIMIT) for limit in hand.cfg.tor_max)
        self.sample = np.zeros(1, dtype=feedback.HAND_STATE_DTYPE)[0]
        feedback.clear_tactile(self.sample)
        self.next_read_ns = 0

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
        state.update_feedback(self.sample)
        self._publish_feedback()

    def _publish_feedback(self):
        self.io.feedback.write(**{key: self.sample[key] for key in self.io.feedback.field_names})

    def hold(self, deadline_ns, check_abort):  # 保持以新的实测为准。无可靠反馈时结束会话，不在保护状态重试。
        hand, io = self.hand, self.io
        cfg, now = hand.cfg, time.monotonic_ns()
        stamp, after = int(self.sample["timestamp_ns"]), hand.last_write_ns
        earliest = max(now, io.next_send_ns.value)
        if not (after < stamp <= now and earliest + cfg.submission_budget_ns < stamp + cfg.hold_max_age_ns):
            check_abort()
            read_by = deadline_ns - cfg.submission_budget_ns
            if time.monotonic_ns() + cfg.submission_budget_ns >= read_by:
                raise commands.CommandExpired("XHand hold budget exhausted")
            self.read(deadline_ns=read_by)
            stamp = int(self.sample["timestamp_ns"])
            reject_if(stamp <= after, "XHand hold feedback stale", commands.FeedbackUnavailable)
        io.safety.require_ready()
        target = np.clip(validate_hand_feedback(self.sample["qpos"]), *XHAND_RATED_LIMITS)
        io.hold_target[:], io.hold_feedback_ns.value = target, stamp
        deadline = min(deadline_ns, stamp + cfg.hold_max_age_ns)
        return hand.send_position(target, stamp, deadline, check_abort, tor_max=hand.hold_tor_max)

    def handle_request(self, op, deadline_ns, stamp, target):
        io, streaming = self.io, op in ("stream", "stream_hold")  # 普通停止允许清理保持，急停禁写。父进程取消回位。

        def cancelled():
            return io.cancel.value or io.closing.value or io.emergency.is_set() or (streaming and io.stop.is_set())

        def check_abort():
            reject_if(cancelled(), "XHand operation cancelled", commands.OperationCancelled)

        def lifecycle_cancelled():
            return cancelled() or time.monotonic_ns() >= deadline_ns

        reject_if(time.monotonic_ns() >= deadline_ns, f"XHand {op} expired before SDK entry", commands.CommandExpired)
        if op != "connect":
            io.safety.require_ready()
        check_abort()
        if op in HOLD_COMMANDS:
            return self.hold(deadline_ns, check_abort)
        if op == "home":
            return self.hand.send_position(self.hand.cfg.home_qpos_rad, stamp, deadline_ns, check_abort, tor_max=self.home_tor_max)
        if op == "stream":
            return self.hand.send_position(target, stamp, deadline_ns, check_abort)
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
                    request_id, op, deadline_ns, stamp, target = pipe.recv()
                except EOFError:
                    pipe.close()
                    return
                result = error = None
                try:
                    self.hand.request_id, self.hand.operation = request_id, op
                    result = self.handle_request(op, deadline_ns, stamp, target)
                except Exception as exc:  # noqa: BLE001 -- 保留可传输的 SDK 异常给请求方。
                    error = exc
                finally:
                    self.hand.request_id = 0
                metadata = self.hand.calibration.metadata if op in ("calibrate", "connect") else None
                pipe.send((request_id, result, error, metadata))
                if op == "connect" and error is not None:
                    return
            if io.ready.value and not io.closing.value and time.monotonic_ns() >= self.next_read_ns:  # 每次一条，给反馈采样留时。
                self.read()

def run_hand(cfg, channels, io, pipe):
    configure_logging()
    hand = XHand(cfg, tactile_channels=channels, io=io)
    with pipe:
        try:
            XHandController(hand).run(pipe)
        except BaseException as exc:  # noqa: BLE001 -- owner 异常退出时必须通知臂停止。
            io.closing.value = True  # 臂恢复时会清除普通停止信号，先永久拒绝新请求。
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
