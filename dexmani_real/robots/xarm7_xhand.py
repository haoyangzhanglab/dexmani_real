"""父进程编排臂手动作，各设备的 SDK 由独立子进程持有。"""

import math
import time
from collections.abc import Callable
from typing import Literal

import numpy as np

from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.robot_model import ARM_DOF
from dexmani_real.robots import commands
from dexmani_real.robots.commands import RobotState
from dexmani_real.robots.xarm7.process import XArm7Process
from dexmani_real.robots.xhand.process import XHandProcess
from dexmani_real.utils import INITIAL_STATE_TIMEOUT_S, raise_cleanup_errors, reject_if, require, sample_is_fresh


class XArm7XHand:
    def __init__(self, arm_config, hand_config, *, motion, check_services: Callable[[], None]):
        self.arm_config, self.hand_config = arm_config, hand_config
        self.arm_lower, self.arm_upper = np.array([arm_config.joint_limit_lower, arm_config.joint_limit_upper])
        self.hand_lower, self.hand_upper = np.array([hand_config.qpos_min_rad, hand_config.qpos_max_rad])
        self.motion, self.check_services = motion, check_services
        self.arm: XArm7Process | None = None
        self.command_id = 0
        self.targets = commands.CommandStream()
        self.target_speeds = commands.target_speeds(arm_config, hand_config)
        self.hand: XHandProcess | None = None
        self.connected = False

    def check_health(self) -> None:
        if self.arm is not None:
            self.arm.check_error()
        if self.hand is not None:
            self.hand.check_error()
        self.check_services()

    def check_motion_allowed(self) -> None:
        self.check_health()
        self.motion.hand_safety.require_ready()
        stopped = self.motion.stop_signal.is_set()
        if stopped or self.motion.estop_request:
            reason = self.arm.io.stop_reason.value.decode() if self.arm and stopped else None
            raise commands.OperationCancelled(reason or "device operation cancelled")

    def operation_cancelled(self, epoch: int, poll_operator: Callable[[], bool] | None = None) -> bool:
        self.check_health()
        return (poll_operator is not None and poll_operator()) or not self.motion.operation_current(epoch)

    def connect(self, *, tactile_channels: tuple[str, ...] = ()):
        reject_if(self.arm is not None or self.hand is not None, "robot already connected", commands.RobotError)
        cancel_epoch = self.motion.cancel_epoch

        def cancelled():
            return self.operation_cancelled(cancel_epoch) or self.motion.stop_signal.is_set()

        # 各运行入口的 finally 统一关闭设备，也覆盖部分连接失败。
        reject_if(cancelled(), "robot startup cancelled", commands.OperationCancelled)
        self.arm = XArm7Process(self.arm_config, motion=self.motion)
        self.arm.connect(check_services=self.check_services)
        reject_if(cancelled(), "robot startup cancelled before hand connection", commands.OperationCancelled)
        if self.hand_config.enabled:
            self.hand = XHandProcess(self.hand_config, tactile_channels=tactile_channels, motion=self.motion)
            self.hand.connect(cancel_requested=cancelled)
        self.connected = True

        deadline = time.monotonic() + INITIAL_STATE_TIMEOUT_S
        while not cancelled():
            row = self.read_state()
            reject_if(time.monotonic() >= deadline, "startup feedback timeout", commands.RobotError)
            if not row.feedback_issue(self.arm_config, self.hand_config):
                if not cancelled():
                    return
                break
            time.sleep(0.005)
        raise commands.OperationCancelled("robot startup cancelled")

    def calibrate_tactile(self, *, cancel_epoch: int, poll_operator: Callable[[], bool]) -> bool:
        if self.hand is None:
            raise commands.RobotError("XHand unavailable for tactile calibration")

        def cancelled():
            return self.operation_cancelled(cancel_epoch, poll_operator)

        reject_if(cancelled(), "tactile calibration cancelled before stopping", commands.OperationCancelled)
        self.stop()
        reject_if(cancelled(), "tactile calibration cancelled after stopping", commands.OperationCancelled)
        return self.hand.calibrate_tactile(cancel_requested=cancelled)

    def read_hand(self) -> np.ndarray | None:
        """保留原始告警标志。要求停机的操作仍禁止使用过流反馈运动。"""
        if self.hand is None:
            return None
        frame = self.hand.latest_feedback()
        protected = not self.motion.hand_safety.warn_only.value
        if protected and frame["overcurrent"][0] and not self.motion.stop_signal.is_set():
            self.motion.stop_signal.set()
            raise commands.HandOvercurrent("XHand feedback reported overcurrent")
        return frame

    @property
    def arm_hold_pending(self) -> bool:
        last = self.targets.last
        if last is None or not last.command.arm_hold:
            return False
        return self.arm is None or not self.arm.io.servo_accepted(last.command_id)

    def feedback_streams(self):
        assert self.arm is not None
        streams = {"arm": self.arm.io.feedback}
        if self.hand is not None:
            streams["hand"] = self.hand.io.feedback
        return streams

    def read_state(self) -> RobotState:
        if not self.connected or self.arm is None:
            raise commands.RobotError("robot is not connected")
        with self.motion.stop_on_error():
            return RobotState(self.arm.snapshot(), self.read_hand())

    def service_feedback(self, snapshot: RobotState | None = None) -> None:
        with self.motion.stop_on_error():
            # read_state 已检查两个设备进程及其故障通道。
            if snapshot is None and self.arm is not None:
                self.arm.check_error()
            frame = self.read_hand() if snapshot is None else snapshot.hand
            self.check_services()
            if frame is not None and not self.motion.stop_signal.is_set():
                self._hand_feedback_deadline_ns(int(frame["timestamp_ns"][0]))

    def _hand_feedback_deadline_ns(self, stamp: int) -> int:
        if not sample_is_fresh(stamp, self.hand_config.feedback_max_age_s, time.monotonic_ns()):
            raise commands.FeedbackUnavailable("current hand feedback unavailable/stale")
        return stamp + self.hand_config.feedback_max_age_ns

    def prepare_streaming(self, cancel_epoch, *, period_ns: int, service=None):
        service = service or self.service_feedback
        service()
        require(
            self.motion.operation_current(cancel_epoch),
            "cancelled before streaming preparation",
            commands.OperationCancelled,
        )
        assert self.arm is not None
        self.arm.prepare(cancel_epoch, service=service)
        self.check_motion_allowed()
        self.targets.period_ns, self.targets.last = period_ns, None

    def send_action(
        self, command, arm_expires_ns, submit_by_ns=None, *, state=None, failed=None, register=None, origin=None
    ):
        """在线预算不足且未发布时返回 None。只有臂已发布且手部已确认才推进连续限速参考。"""
        deadline = self.targets.limit(arm_expires_ns)
        if submit_by_ns is not None:
            deadline = min(deadline, submit_by_ns)
        self.command_id += 1
        attempt = commands.CommandSubmission(
            time.monotonic_ns(), int(deadline), command, int(arm_expires_ns), self.command_id
        )
        if register is not None:
            register(attempt)
        try:
            if origin is not None and command.hand_qpos is not None:
                attempt.observe_hand(origin.hand)
            if not self._submit_command(attempt, state):
                if origin is not None:
                    return None
                raise commands.CommandExpired("insufficient time for joint arm and hand submission")
            attempt.stage = "complete"
            self.targets.last = attempt
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                self.motion.request_emergency_stop()
            if failed:
                failed(attempt.failure_event(exc))
            raise
        return attempt

    def earliest_submission_ns(self, command, *, state=None):
        """首步相对实测限速。连续动作分别用邮箱发布和 SDK 写入起点算最早提交时间。"""
        previous, period = self.targets.last_joint_submission, self.targets.period_ns
        require(period > 0, "streaming period is unset")
        if previous is not None:
            delta = command.joint_delta(previous.command.arm_qpos, previous.command.hand_qpos)
        elif state is not None:
            delta = command.joint_delta(state.arm["qpos"][0], robot_model.validate_hand_feedback(state.hand["qpos"][0]))
        else:
            return 0
        if state is None:
            steps = np.abs(delta)
        else:
            steps = commands.check_target_steps(delta, self.target_speeds, dt_s=period * 1e-9)
        if previous is None:
            return 0
        required = steps / self.target_speeds * 1e9
        if state is None and (not np.isfinite(required).all() or required.max() > period + 1):
            return 0  # 等待不能解决超速，交由提交入口拒绝并记录。
        arm, write = previous.arm_published_ns, previous.hand_write
        assert arm is not None and write is not None
        arm_dt, hand_dt = math.ceil(required[:ARM_DOF].max()), math.ceil(required[ARM_DOF:].max())
        return max(arm + min(period, arm_dt), write.started_ns + min(period, hand_dt))

    def _check_position(self, attempt: commands.CommandSubmission, state: RobotState | None) -> None:
        command = attempt.command
        robot_model.validate_arm_target(command.arm_qpos, self.arm_lower, self.arm_upper)
        if command.hand_qpos is not None:
            attempt.stage = "hand_validation"
            robot_model.validate_hand_target(command.hand_qpos, self.hand_lower, self.hand_upper)
        # 交接、回放和点动沿用已核对的快照，其余从反馈缓存取最新实测。
        if state is None:
            state = self.read_state()
        state.require_feedback(self.arm_config, self.hand_config)
        attempt.stage = "arm_tracking"
        measured = state.arm["qpos"][0]
        require(np.isfinite(measured).all(), "nonfinite arm feedback", commands.FeedbackUnavailable)
        attempt.arm_feedback = state.arm[0]
        previous = self.targets.last
        if previous is not None and previous.command.arm_qpos is not None:
            attempt.previous_command_id = previous.command_id
            attempt.previous_arm_target = previous.command.arm_qpos
        limit = self.arm_config.max_tracking_error_deg
        if limit is not None:
            targets = (command.arm_qpos, attempt.previous_arm_target)
            peak = max(np.max(np.abs(q - measured)) for q in targets if q is not None)
            if peak > math.radians(limit) + 1e-9:
                raise commands.OperationCancelled(f"arm tracking error {math.degrees(peak):.3f}° exceeds {limit:g}°")
        if command.hand_qpos is not None:
            attempt.observe_hand(state.hand)
            attempt.stage = "target_step"
            try:
                due = self.earliest_submission_ns(command, state=state)
            except ValueError as exc:
                raise commands.OperationCancelled(str(exc)) from exc
            reject_if(attempt.attempt_ns < due, "target step too early", commands.OperationCancelled)

    def _submit_command(self, attempt, state):
        # 所有目标在首次副作用前校验。任何异常都停止运动，但预算不足可以跳过未发布的一拍。
        cmd, arm = attempt.command, self.arm
        if not self.connected or arm is None:
            raise commands.RobotError("arm device unavailable")
        hand = self.hand if cmd.hand_qpos is not None else None
        with self.motion.stop_on_error():
            if cmd.hand_qpos is not None and (hand is None or not hand.is_connected):
                raise commands.RobotError("hand device unavailable")
            if not cmd.arm_hold:
                self._check_position(attempt, state)
            publish_by = attempt.submit_by_ns
            stamp = attempt.hand_feedback_timestamp_ns
            if hand:
                attempt.stage = "hand_feedback"
                attempt.observe_hand(self.read_hand())
                attempt.submit_by_ns = min(publish_by, self._hand_feedback_deadline_ns(stamp))
                publish_by = attempt.submit_by_ns - self.hand_config.submission_budget_ns
            attempt.stage = "runtime_precheck"
            self.check_motion_allowed()
            if hand and not hand.submission_fits(attempt.submit_by_ns):
                attempt.stage = "insufficient_budget"
                return False
            attempt.stage = "arm_publication"
            attempt.arm_published_ns = arm.submit(attempt, publish_by)
            if hand:
                attempt.stage = "hand_submission"
                hand.submit(cmd.hand_qpos, stamp, attempt.submit_by_ns, self.check_motion_allowed, attempt=attempt)
            attempt.stage = "runtime_postcheck"
            self.check_motion_allowed()
            return True

    def stop(self, *, mode: Literal["hold", "home", "close"] = "hold"):
        """先通知臂停止，再保持手。即使手部失败，也要等待臂的实测停稳回执。"""
        self.motion.stop_signal.set()
        errors: list[tuple[str, BaseException]] = []
        hand, arm, closing = self.hand, self.arm, mode == "close"
        cleanup = self.motion.cleanup_stage
        if mode != "home" and hand and (not closing or hand.is_connected):
            with cleanup(errors, "hand_hold"):
                if self.motion.estop_request or self.motion.hand_safety.fault:
                    hand.check_error()
                    self.motion.hand_safety.require_ready()
                else:
                    hand.hold()
        if arm and (not closing or arm.io.device_claimed.is_set()):
            with cleanup(errors, "arm_stop_confirm"):
                arm.wait_physical_stop(service=self.service_feedback if mode == "home" and hand else None)
        errors.sort(key=lambda e: isinstance(e[1], commands.OperationCancelled))
        raise_cleanup_errors("robot", errors)

    def service_idle(self):
        stopped = self.motion.stop_signal.is_set() or self.motion.estop_request
        if stopped and (
            (self.hand and not self.hand.hold_confirmed_ns) or (self.arm and not self.arm.physical_stop_confirmed)
        ):
            self.stop()
        if self.connected:
            self.service_feedback()

    def close(self):
        errors: list[tuple[str, BaseException]] = []
        with self.motion.cleanup_stage(errors, "stop"):
            self.stop(mode="close")
        if self.hand:
            with self.motion.cleanup_stage(errors, "hand_disconnect"):
                self.hand.disconnect()
                self.hand = None
        if self.arm:
            with self.motion.cleanup_stage(errors, "arm_close"):
                self.arm.close()
                self.arm = None
        self.connected = False
        raise_cleanup_errors("robot", errors)
