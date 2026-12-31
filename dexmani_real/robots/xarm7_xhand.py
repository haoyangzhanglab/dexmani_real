"""父进程编排臂手动作，各设备的 SDK 由独立子进程持有。"""

import math
import time
from collections.abc import Callable
from typing import Literal
import numpy as np
from dexmani_real import utils
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.robots import commands
from dexmani_real.robots.errors import CommandExpired, FeedbackUnavailable, OperationCancelled, RobotError
from dexmani_real.robots.xarm7.process import XArm7Process
from dexmani_real.robots.xhand.process import XHandProcess
from dexmani_real.robots.xhand.tactile_calibration import TactileCalibration
from dexmani_real.utils import reject_if, require, require_value

class XArm7XHand:
    def __init__(
        self, arm_config, hand_config, environment,
        *, motion, check_services: Callable[[], None], table_config,
    ):
        self.arm_config, self.hand_config = arm_config, hand_config
        self.fk = XArm7Kinematics()
        self.eef_bounds_m = environment.eef_bounds_m
        self.environment, self.table_config = environment, table_config
        self.arm_lower, self.arm_upper = np.array([arm_config.joint_limit_lower, arm_config.joint_limit_upper])
        self.hand_lower, self.hand_upper = np.array([hand_config.qpos_min_rad, hand_config.qpos_max_rad])

        self.motion = motion
        self.check_services = check_services
        self.arm: XArm7Process | None = None
        self.targets = commands.CommandStream()
        self.target_speeds = commands.target_speeds(arm_config, hand_config)
        self.hand: XHandProcess | None = None
        self.connected = False
        self.command_id = 0

    def check_health(self) -> None:
        for device in (self.arm, self.hand):
            if device:
                device.check_error()
        self.check_services()

    def check_motion_allowed(self) -> None:
        self.check_health()
        self.motion.hand_safety.require_ready()
        stop_requested = self.motion.stop_signal.is_set()
        if stop_requested or self.motion.estop_request:
            reason = self.arm.io.stop_reason.value.decode() if self.arm and stop_requested else None
            raise OperationCancelled(reason or "device operation cancelled")

    def operation_cancelled(self, epoch: int) -> bool:
        self.check_health()
        return not self.motion.operation_current(epoch)

    def connect(self, *, tactile_channels: tuple[str, ...] = ()):
        reject_if(self.arm is not None or self.hand is not None, "robot already connected", RobotError)
        cancel_epoch = self.motion.cancel_epoch
        arm = self.arm = XArm7Process(self.arm_config, self.eef_bounds_m, motion=self.motion)

        def check():
            self.check_health()
            require(
                self.motion.streaming_allowed(cancel_epoch) and not arm.io.closing.is_set(),
                "startup cancelled",
                OperationCancelled,
            )

        arm.connect(check_abort=check)
        if self.hand_config.enabled:
            utils.logger.warning(
                "示教、策略控制和回放执行期间，XHand 过流只告警，请及时停止检查。"
                "其余阶段过流会锁存故障并请求停止。"
            )
            self.hand = XHandProcess(self.hand_config, tactile_channels=tactile_channels, motion=self.motion)
            self.hand.connect(check_abort=check)

        deadline_s = time.monotonic() + utils.INITIAL_STATE_TIMEOUT_S
        self.connected = True
        while True:
            check()
            state = self.read_state()
            reject_if(time.monotonic() >= deadline_s, "startup feedback timeout", RobotError)
            if not self.feedback_issue(state):
                return check()
            time.sleep(utils.SERVICE_POLL_S)

    def calibrate_tactile(self, *, cancel_epoch: int) -> TactileCalibration | None:
        hand = require_value(self.hand, "XHand unavailable for tactile calibration", RobotError)

        def check():
            reject_if(self.operation_cancelled(cancel_epoch), "calibration cancelled", OperationCancelled)

        check()
        self.stop()
        return hand.calibrate_tactile(check_abort=check)

    def read_hand(self) -> np.void | None:
        return self.hand.latest_feedback() if self.hand is not None else None

    def arm_servo_accepted(self, command_id: int) -> bool:
        return self.arm is not None and self.arm.io.servo_accepted(command_id)

    @property
    def arm_hold_pending(self) -> bool:
        last = self.targets.last
        return bool(last and last.command.arm_hold and not self.arm_servo_accepted(last.command_id))

    def _connected_arm(self) -> XArm7Process:
        return require_value(self.arm if self.connected else None, "robot is not connected", RobotError)

    def read_state(self) -> commands.RobotState:
        arm = self._connected_arm()
        with self.motion.stop_on_error():
            return commands.RobotState(arm.snapshot(), self.read_hand())

    def feedback_issue(self, state: commands.RobotState) -> str | None:
        now_ns = time.monotonic_ns()
        if not utils.sample_is_fresh(state.arm["timestamp_ns"], self.arm_config.feedback_max_age_s, now_ns):
            return "arm_feedback_stale"
        if self.hand_config.enabled:
            if state.hand is None:
                return "hand_feedback_unavailable"
            if not utils.sample_is_fresh(
                state.hand["timestamp_ns"], self.hand_config.feedback_max_age_s, now_ns,
            ):
                return "hand_timestamp_ns_unavailable_or_stale"
        return None

    def require_feedback(
        self, state: commands.RobotState | None = None, *, stage="device feedback",
    ) -> commands.RobotState:
        if state is None:
            state = self.read_state()
        if issue := self.feedback_issue(state):
            raise FeedbackUnavailable(f"{stage}: {issue}")
        return state

    def service_feedback(self, snapshot: commands.RobotState | None = None) -> None:
        with self.motion.stop_on_error():
            # 复用 read_state 的快照时，两个设备的故障通道已经检查过。
            if snapshot is None and self.arm is not None:
                self.arm.check_error()

            hand_frame = self.read_hand() if snapshot is None else snapshot.hand
            self.check_services()
            if hand_frame is not None and not self.motion.stop_signal.is_set():
                self.hand_feedback_deadline_ns(int(hand_frame["timestamp_ns"]))

    def hand_feedback_deadline_ns(self, stamp: int) -> int:
        expires_ns = stamp + self.hand_config.feedback_max_age_ns
        require(0 < stamp <= time.monotonic_ns() < expires_ns, "stale hand feedback", FeedbackUnavailable)
        return expires_ns

    def prepare_streaming(self, cancel_epoch, *, period_ns: int, service=None):
        service = service or self.service_feedback
        service()
        require(self.motion.operation_current(cancel_epoch), "streaming cancelled", OperationCancelled)
        self._connected_arm().prepare(cancel_epoch, service=service)
        self.check_motion_allowed()
        self.targets.period_ns, self.targets.last = period_ns, None

    def send_action(
        self, command: commands.RobotCommand,
        arm_expires_ns: int, submit_by_ns: int | None = None,
        *, state: commands.RobotState | None,
        failed=None, register=None,
        origin: commands.RobotState | None = None,
        ik_tracking_limit_rad: float | None = None,
    ) -> commands.CommandSubmission | None:
        """复核求解快照 origin 和提交反馈 state。发布前预算不足可返回 None。"""
        deadline_ns = self.targets.limit(
            arm_expires_ns if submit_by_ns is None else min(arm_expires_ns, submit_by_ns)
        )
        if origin is not None and submit_by_ns is not None:
            hand_budget_ns = self.hand_config.submission_budget_ns if command.hand_qpos is not None else 0
            if time.monotonic_ns() + hand_budget_ns >= submit_by_ns:
                return None

        self.command_id += 1
        attempt = commands.CommandSubmission(
            attempt_ns=time.monotonic_ns(),
            submit_by_ns=int(deadline_ns),
            command=command,
            arm_expires_ns=int(arm_expires_ns),
            command_id=self.command_id,
        )
        if register is not None:
            register(attempt)

        try:
            with self.motion.stop_on_error():
                if not self._submit_command(attempt, state, origin, ik_tracking_limit_rad):
                    require(origin is not None, "insufficient joint submission time", CommandExpired)
                    return None

                # 仅完整提交能成为下一拍的限速参考。
                attempt.stage, self.targets.last = "complete", attempt
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                self.motion.request_emergency_stop()
            if failed:
                failed(attempt.failure_event(exc))
            raise
        return attempt

    def earliest_submission_ns(self, command, *, state=None):
        """首步相对实测限速。连续动作分别用邮箱发布和 SDK 写入起点算最早提交时间。"""
        previous = self.targets.last_joint_submission
        period_ns = self.targets.period_ns
        require(period_ns > 0, "streaming period is unset")

        if previous is not None:
            delta_rad = command.joint_delta(previous.command.arm_qpos, previous.command.hand_qpos)
        elif state is not None:
            delta_rad = command.joint_delta(
                state.arm["qpos"],
                robot_model.validate_feedback("hand", state.hand["qpos"]),
            )
        else:
            return 0

        # 预估与提交共用弧度容差，固定的时间容差会随关节限速改变允许步长。
        try:
            step_rad = commands.check_target_steps(delta_rad, self.target_speeds, dt_s=period_ns * 1e-9)
        except ValueError:
            if state is None:
                return 0  # 等待不能解决超速，交由提交入口拒绝并记录。
            raise
        if previous is None:
            return 0

        joint_dt_ns = step_rad / self.target_speeds * 1e9
        arm_published_ns, hand_write = previous.arm_published_ns, previous.hand_write
        assert arm_published_ns is not None and hand_write is not None
        arm_dt_ns = math.ceil(joint_dt_ns[:robot_model.ARM_DOF].max())
        hand_dt_ns = math.ceil(joint_dt_ns[robot_model.ARM_DOF:].max())
        return max(
            arm_published_ns + min(period_ns, arm_dt_ns),
            hand_write.started_ns + min(period_ns, hand_dt_ns),
        )

    def _check_position(
        self, attempt: commands.CommandSubmission,
        state: commands.RobotState | None, ik_tracking_limit_rad: float | None,
    ) -> int:
        """记录跟踪检查使用的实测，返回限速和跟踪所用的最早采样时刻。"""
        command = attempt.command
        arm_target = robot_model.validate_arm_target(command.arm_qpos, self.arm_lower, self.arm_upper)
        attempt.stage = "arm_workspace"
        require(
            self.fk.in_workspace(arm_target, self.eef_bounds_m),
            "arm target outside workspace",
            OperationCancelled,
        )
        if command.hand_qpos is not None:
            attempt.stage = "hand_validation"
            robot_model.validate_hand_target(command.hand_qpos, self.hand_lower, self.hand_upper)

        # 求解快照仍是限速基准，跟踪误差须用提交前的最新反馈。
        refresh = state is not None and ik_tracking_limit_rad is not None
        state = self.require_feedback(state)
        attempt.stage = "arm_tracking"
        latest = self._connected_arm().snapshot() if refresh else state.arm
        attempt.arm_feedback = int(latest["timestamp_ns"]), int(latest["sequence"])
        if refresh:
            require(
                latest["timestamp_ns"] >= state.arm["timestamp_ns"]
                and utils.sample_is_fresh(
                    latest["timestamp_ns"], self.arm_config.feedback_max_age_s, time.monotonic_ns(),
                ),
                "stale IK submission feedback", FeedbackUnavailable,
            )

        q_measured = latest["qpos"]
        require(np.isfinite(q_measured).all(), "nonfinite arm feedback", FeedbackUnavailable)
        require(
            self.fk.in_workspace(q_measured, self.eef_bounds_m),
            "arm feedback outside workspace",
            FeedbackUnavailable,
        )

        limit_deg = self.arm_config.max_tracking_error_deg
        if ik_tracking_limit_rad is not None:
            limit_deg = min(limit_deg or math.inf, math.degrees(ik_tracking_limit_rad))
        if limit_deg is not None:
            previous = self.targets.last
            # 上个目标可能仍在执行，新目标也须在当前实测的允许误差内。
            arm_targets = (command.arm_qpos, previous.command.arm_qpos if previous else None)
            max_error_rad = max(
                np.max(np.abs(q_target - q_measured)) for q_target in arm_targets if q_target is not None
            )
            if max_error_rad > math.radians(limit_deg) + 1e-9:
                raise OperationCancelled(
                    f"arm tracking error {math.degrees(max_error_rad):.3f}° exceeds {limit_deg:g}°"
                )

        if command.hand_qpos is not None:
            attempt.observe_hand(state.hand)
            attempt.stage = "target_step"
            try:
                due_ns = self.earliest_submission_ns(command, state=state)
            except ValueError as exc:
                raise OperationCancelled(str(exc)) from exc
            reject_if(attempt.attempt_ns < due_ns, "target step too early", OperationCancelled)
        return int(state.arm["timestamp_ns"])

    def _submit_command(self, attempt, state, origin, ik_tracking_limit_rad):
        command = attempt.command
        arm = self._connected_arm()
        hand = None
        if command.hand_qpos is not None:
            hand = self.hand
            require(hand and hand.is_connected, "hand device unavailable", RobotError)
            if origin is not None:
                attempt.observe_hand(origin.hand)

        publish_by_ns = attempt.submit_by_ns
        if not command.arm_hold:
            oldest_arm_ns = self._check_position(attempt, state, ik_tracking_limit_rad)
            if origin is not None:
                origin_arm_ns = int(origin.arm["timestamp_ns"])
                require(
                    0 < origin_arm_ns <= attempt.attempt_ns,
                    "invalid arm feedback time", FeedbackUnavailable,
                )
                oldest_arm_ns = min(oldest_arm_ns, origin_arm_ns)
            arm_deadline_ns = oldest_arm_ns + int(self.arm_config.feedback_max_age_s * 1e9)
            publish_by_ns = min(publish_by_ns, arm_deadline_ns)

        # 臂反馈只约束发布时刻。手部写入须预留预算，且在手部反馈过期前确认。
        if hand:
            attempt.stage = "hand_feedback"
            attempt.observe_hand(self.read_hand())
            attempt.submit_by_ns = min(
                attempt.submit_by_ns, self.hand_feedback_deadline_ns(attempt.hand_feedback_ns),
            )
            publish_by_ns = min(publish_by_ns, attempt.submit_by_ns - self.hand_config.submission_budget_ns)

        attempt.stage = "runtime_precheck"
        self.check_motion_allowed()
        if hand and not hand.submission_fits(attempt.submit_by_ns):
            attempt.stage = "insufficient_budget"
            return False

        attempt.stage = "arm_publication"
        attempt.arm_published_ns = arm.submit(attempt, publish_by_ns)
        if hand:
            attempt.stage = "hand_submission"
            hand.submit(attempt, self.check_motion_allowed)

        attempt.stage = "runtime_postcheck"
        self.check_motion_allowed()
        return True

    def stop(
        self, *, mode: Literal["hold", "close"] = "hold",
        register: Callable[[commands.HandHold], None] | None = None,
    ):
        """先通知臂停止，再保持手。即使手部失败，也要等待臂的实测停稳回执。"""
        self.motion.stop_signal.set()
        errors: list[tuple[str, BaseException]] = []
        hand, arm = self.hand, self.arm
        closing = mode == "close"
        if hand and (not closing or hand.is_connected):
            self.motion.cleanup(errors, "hand_hold", self._stop_hand, hand, register)

        # 已进入关闭流程的臂由 arm.close() 核对最终停稳回执，不能再等实时反馈。
        if arm and (not closing or (arm.io.device_claimed.is_set() and not arm.io.closing.is_set())):
            self.motion.cleanup(errors, "arm_stop_confirm", arm.wait_physical_stop, service=None)

        errors.sort(key=lambda e: isinstance(e[1], OperationCancelled))
        utils.raise_cleanup_errors("robot", errors)

    def _stop_hand(self, hand, register):
        if self.motion.estop_request or self.motion.hand_safety.fault:
            hand.check_error()
            self.motion.hand_safety.require_ready()
        else:
            hand.hold(register=register)

    def service_idle(self):
        if self.motion.stop_signal.is_set() or self.motion.estop_request:
            hand_held = not self.hand or (self.hand.last_hold and self.hand.last_hold.hand_confirmed_ns)
            if not hand_held or (self.arm and not self.arm.io.standstill_confirmed(self.arm_config)):
                self.stop()
        if self.connected:
            self.service_feedback()

    def close(self):
        errors: list[tuple[str, BaseException]] = []
        self.motion.cleanup(errors, "stop", self.stop, mode="close")
        self.connected = False

        # 超时后保留尚未退出的设备，下一次 close 继续等待。
        if self.hand:
            self.motion.cleanup(errors, "hand_disconnect", self.hand.disconnect)
            if self.hand.process is None:
                self.hand = None
        if self.arm:
            self.motion.cleanup(errors, "arm_close", self.arm.close)
            if self.arm.process is None:
                self.arm = None
        utils.raise_cleanup_errors("robot", errors)
