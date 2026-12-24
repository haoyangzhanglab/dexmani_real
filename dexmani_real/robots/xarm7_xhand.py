"""父进程编排臂手动作，各设备的 SDK 由独立子进程持有。"""

import logging
import math
import time
from collections.abc import Callable
from typing import Literal, cast

import numpy as np

from dexmani_real.kinematics.robot_model import (
    ARM_DOF,
    validate_arm_target,
    validate_hand_feedback,
    validate_hand_target,
)
from dexmani_real.robots import commands
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.state import RobotState
from dexmani_real.robots.xarm7.process import XArm7Process
from dexmani_real.robots.xhand.feedback import OVERCURRENT_WARNING_CODE
from dexmani_real.robots.xhand.process import XHandProcess
from dexmani_real.utils.log import raise_cleanup_errors
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S, sample_is_fresh, sampling_period_ns

logger = logging.getLogger(__name__)
HAND_HOME_OUTPUT_LIMIT = 150


class XArm7XHand:
    """统一发布臂手目标，保留请求、部分提交和后续伺服回执各自的含义。"""

    def __init__(
        self,
        arm_config,
        hand_config,
        *,
        motion: MotionAuthority,
        check_services: Callable[[], None] | None = None,
        strict_hand_crc: bool = False,
    ):
        self.arm_config, self.hand_config = arm_config, hand_config
        self.arm_lower = np.asarray(arm_config.joint_limit_lower, dtype=np.float64)
        self.arm_upper = np.asarray(arm_config.joint_limit_upper, dtype=np.float64)
        self.hand_lower = np.array(hand_config.qpos_min_rad, dtype=np.float64, copy=True)
        self.hand_upper = np.array(hand_config.qpos_max_rad, dtype=np.float64, copy=True)
        self.hand_home_qpos = hand_config.home_qpos_rad if hand_config.enabled else None
        if self.hand_home_qpos is not None:
            self.hand_home_qpos.setflags(write=False)
        self.motion = motion
        self.check_services = check_services
        self.strict_hand_crc = strict_hand_crc
        self.arm: XArm7Process | None = None
        self.command_id = 0
        self.arm_receipts: dict[int, dict] = {}
        self.targets = commands.CommandStream()
        self.target_speeds = commands.target_speeds(arm_config, hand_config)
        self.hand: XHandProcess | None = None
        self.connected = False

    def check_health(self) -> None:
        """普通停止期间仍需上报设备进程和传感器服务的故障。"""
        if self.arm is not None:
            self.arm.check_error()
        if self.hand is not None:
            self.hand.check_error()
        if self.check_services is not None:
            self.check_services()

    @property
    def stop_reason(self) -> str | None:
        return self.motion.hand_safety.fault or (self.arm.stop_reason if self.arm is not None else None)

    def check_motion_allowed(self) -> None:
        """健康检查先于流式提交的停止和急停检查。"""
        self.check_health()
        self.motion.hand_safety.require_ready()
        if self.motion.stop_signal.is_set() or self.motion.emergency_signal.is_set():
            raise commands.OperationCancelled(self.stop_reason or "device operation cancelled")

    def operation_cancelled(self, epoch: int, poll_operator: Callable[[], bool] | None = None) -> bool:
        """先检查设备与外部服务。本代操作可在普通停止期间继续准备或回位。"""
        self.check_health()
        return (poll_operator is not None and poll_operator()) or not self.motion.operation_current(epoch)

    def connect(self, *, tactile_channels: tuple[str, ...] = (), record_receipts: bool = False):
        if self.arm is not None or self.hand is not None:
            raise commands.RobotError("robot still owns devices; close the old connection before reconnecting")
        cancel_epoch = self.motion.cancel_epoch

        def cancelled():
            return self.operation_cancelled(cancel_epoch) or (
                self.motion.stop_signal.is_set() and not self.motion.hand_safety.overcurrent_ns.value
            )

        # 各运行入口的 finally 统一关闭设备，也覆盖部分连接失败。
        if cancelled():
            raise commands.OperationCancelled("robot startup cancelled")
        self.arm = XArm7Process(self.arm_config, motion=self.motion)
        self.arm.io.record_receipts = record_receipts
        self.arm_receipts = self.arm.io.receipts
        self.arm.connect(check_services=self.check_services)
        if cancelled():
            raise commands.OperationCancelled("robot startup cancelled before hand connection")
        if self.hand_config.enabled:
            self.hand = XHandProcess(
                self.hand_config, tactile_channels=tactile_channels, strict_crc=self.strict_hand_crc, motion=self.motion
            )
            self.hand.connect(cancel_requested=cancelled)
        self.connected = True
        self._wait_initial_feedback(cancelled)

    def _wait_initial_feedback(self, cancelled: Callable[[], bool]) -> None:
        # 首帧准入前后都要检查取消和超时。
        deadline_ns = time.monotonic_ns() + int(INITIAL_STATE_TIMEOUT_S * 1e9)

        def check_wait():
            if cancelled():
                raise commands.OperationCancelled("robot initial feedback acquisition cancelled")
            if time.monotonic_ns() >= deadline_ns:
                raise commands.RobotError("robot initial feedback acquisition timed out")

        while True:
            check_wait()
            state = self.read_state()
            check_wait()
            issue = state.feedback_issue(self.arm_config, self.hand_config)
            if issue is None and (self.hand is None or not self.hand.feedback_interrupted()):
                return
            time.sleep(0.005)

    def recover_hand(self, epoch: int, requested_ns: int) -> bool:
        """仅供待命时按 B 调用，重新确认臂停稳后由手部进程核实本次授权。"""
        assert self.arm is not None and self.hand is not None

        def check_abort():
            if self.operation_cancelled(epoch):
                raise commands.OperationCancelled("XHand recovery cancelled")

        check_abort()
        if not self.arm.physical_stop_confirmed or self.arm.io.stop_observed_ns.value > requested_ns:
            raise commands.FeedbackUnavailable("请在机械臂停稳后重新按 B")
        self.arm.wait_physical_stop()
        return self.hand.recover(requested_ns, check_abort=check_abort)

    def calibrate_tactile(self, *, cancel_epoch: int, poll_operator: Callable[[], bool] | None = None) -> bool:
        if self.hand is None:
            raise commands.RobotError("XHand unavailable for tactile calibration")

        def cancelled():
            return self.operation_cancelled(cancel_epoch, poll_operator)

        try:
            self.hand_config.validate_calibration()
        except ValueError as exc:
            logger.warning("触觉校准参数无效，%s", exc)
            return False
        if cancelled():
            raise commands.OperationCancelled("tactile calibration cancelled before stopping")
        self.stop()
        if cancelled():
            raise commands.OperationCancelled("tactile calibration cancelled after stopping")
        return self.hand.calibrate_tactile(cancel_requested=cancelled)

    def read_hand(self) -> np.ndarray | None:
        """保留原始告警标志。要求停机的操作仍禁止使用过流反馈运动。"""
        if self.hand is None:
            return None
        frame = self.hand.latest_feedback()
        if (
            frame["overcurrent"][0]
            and not self.motion.hand_safety.warn_only.value
            and not self.motion.stop_signal.is_set()
        ):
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
        """交给采样和录制端的设备历史，发布者始终是各自的设备进程。"""
        assert self.arm is not None
        streams = {"arm": self.arm.io.feedback}
        if self.hand is not None:
            streams["hand"] = self.hand.io.feedback
        return streams

    def read_state(self) -> RobotState:
        """消费来源时间不变的反馈缓存，不执行硬件查询。"""
        if not self.connected or self.arm is None:
            raise commands.RobotError("robot is not connected")
        with self.motion.stop_on_error():
            return RobotState(self.arm.snapshot(), self.read_hand())

    def service_feedback(self, snapshot: RobotState | None = None) -> None:
        """刚读取臂手快照时沿用该帧。拍间只检查臂状态并消费手部反馈。"""
        with self.motion.stop_on_error():
            # read_state 已检查两个设备进程及其故障通道。
            if snapshot is None and self.arm is not None:
                self.arm.check_error()
            frame = self.read_hand() if snapshot is None else snapshot.hand
            if self.check_services is not None:
                self.check_services()
            if frame is not None and not self.motion.stop_signal.is_set():
                self._hand_feedback_deadline_ns(int(frame["timestamp_ns"][0]))

    def _hand_feedback_deadline_ns(self, stamp: int) -> int:
        """按已消费的关节样本来源时间限制写入期限。"""
        if not sample_is_fresh(stamp, self.hand_config.feedback_max_age_s, time.monotonic_ns()):
            raise commands.FeedbackUnavailable("current hand feedback unavailable/stale")
        return stamp + self.hand_config.feedback_max_age_ns

    def prepare_streaming(self, cancel_epoch, *, control_hz: float, poll_operator=None):
        period_ns = sampling_period_ns(control_hz)

        def service():
            interrupted = poll_operator is not None and poll_operator()
            self.service_feedback()
            return interrupted

        # VR 断线会结束本轮，但不会像按键一样撤销 epoch。不能让 prepare 清掉这次停止。
        if service() or not self.motion.operation_current(cancel_epoch):
            raise commands.OperationCancelled("cancelled before streaming preparation")
        cast(XArm7Process, self.arm).prepare(cancel_epoch, service=service)
        self.check_motion_allowed()
        self.targets.period_ns = period_ns
        self.targets.last = None

    def send_action(
        self,
        command: commands.RobotCommand,
        *,
        arm_expires_ns: int,
        submit_by_ns: int | None = None,
        initial_state: RobotState | None = None,
        on_failure: Callable[[dict], None] | None = None,
        on_attempt: Callable[[commands.CommandSubmission], None] | None = None,
        stream_from: RobotState | None = None,
    ) -> commands.CommandSubmission | None:
        """发布臂目标并等待本次手部写入确认。

        stream_from 保留本拍实际使用的反馈时间，initial_state 用于首步限速。
        在线提交预算不足且尚未发布时返回 None。返回完整提交后，仍须独立
        核对首个伺服回执和实测状态，才能判断命令是否被执行及是否到位。
        """
        deadline = self.targets.limit(arm_expires_ns)
        if submit_by_ns is not None:
            deadline = min(deadline, submit_by_ns)
        self.command_id += 1
        attempt = commands.CommandSubmission(time.monotonic_ns(), deadline, command, arm_expires_ns, self.command_id)
        if on_attempt is not None:
            on_attempt(attempt)
        source = stream_from if stream_from is not None else initial_state
        try:
            if source is not None and command.hand_qpos is not None:
                attempt.observe_hand(source.hand)
            if not self._submit_command(attempt, initial_state):
                if stream_from is not None:
                    return None
                raise commands.CommandExpired("insufficient time for joint arm and hand submission")
            attempt.stage = "complete"
            self.targets.last = attempt
        except BaseException as exc:
            if isinstance(exc, commands.HandReplyLate):
                attempt.hand_confirmed_ns = exc.confirmed_ns
            if isinstance(exc, KeyboardInterrupt):
                self.motion.request_emergency_stop()
            # 在线控制在该缺口处断段并重新锚定，不污染已完成的录制。
            if (
                stream_from is not None
                and isinstance(exc, commands.HandFeedbackGap)
                and attempt.arm_published_ns is None
            ):
                raise
            if on_failure is not None:
                try:
                    on_failure(attempt.failure_event(exc))
                except (Exception, KeyboardInterrupt) as error:
                    if isinstance(error, KeyboardInterrupt):
                        self.motion.request_emergency_stop()
                    logger.exception("Could not record submission failure")
            raise
        return attempt

    def _continuous_step_ns(self, command: commands.RobotCommand) -> int | None:
        """相邻联合目标只用一拍额度。臂从邮箱发布算，手从最后一次已核实的 SDK 写入开始算。"""
        previous = self.targets.last_joint_submission
        if previous is None:
            return None
        delta = command.joint_delta(previous.command.arm_qpos, previous.command.hand_qpos)
        period = self.targets.period_ns
        steps = commands.check_target_steps(delta, self.target_speeds, dt_s=period * 1e-9)
        required = steps / self.target_speeds * 1e9
        arm_ns = previous.arm_published_ns
        hand_ns = previous.hand_writes[-1].started_ns
        assert arm_ns is not None and hand_ns is not None
        return max(
            arm_ns + min(period, math.ceil(required[:ARM_DOF].max())),
            hand_ns + min(period, math.ceil(required[ARM_DOF:].max())),
        )

    def earliest_submission_ns(self, command: commands.RobotCommand) -> int:
        """调度只等待本拍可行的动作。不可行请求由提交入口拒绝并记录。"""
        try:
            return self._continuous_step_ns(command) or 0
        except ValueError:
            return 0

    def _check_step(self, attempt: commands.CommandSubmission, state: RobotState) -> None:
        attempt.stage = "target_step"
        if self.targets.period_ns <= 0:
            raise commands.OperationCancelled("control period not set before joint submission")
        try:
            due = self._continuous_step_ns(attempt.command)
            if due is not None:
                if attempt.attempt_ns < due:
                    raise commands.OperationCancelled("target step too early for arm or hand speed limit")
                return
            # 首步和制动后从新鲜实测起算。交接和回放沿用刚核对的起点。
            assert state.hand is not None
            measured = validate_hand_feedback(state.hand["qpos"][0])
            delta = attempt.command.joint_delta(state.arm["qpos"][0], measured)
            commands.check_target_steps(delta, self.target_speeds, dt_s=self.targets.period_ns * 1e-9)
        except ValueError as exc:
            raise commands.OperationCancelled(str(exc)) from exc

    def _check_position(self, attempt: commands.CommandSubmission, state: RobotState | None) -> None:
        command = attempt.command
        validate_arm_target(command.arm_qpos, self.arm_lower, self.arm_upper)
        if command.hand_qpos is not None:
            attempt.stage = "hand_validation"
            validate_hand_target(command.hand_qpos, self.hand_lower, self.hand_upper)
        # 交接、回放和点动沿用已核对的快照，其余从反馈缓存取最新实测。
        if state is None:
            state = self.read_state()
        state.require_feedback(self.arm_config, self.hand_config)
        attempt.stage = "arm_tracking"
        measured = state.arm["qpos"][0]
        if not np.isfinite(measured).all():
            raise commands.FeedbackUnavailable("nonfinite arm feedback")
        assert command.arm_qpos is not None
        previous = self.targets.last
        error = command.arm_qpos - measured
        attempt.arm_tracking.update(
            arm_feedback_ns=int(state.arm["timestamp_ns"][0]),
            arm_feedback_sequence=int(state.arm["sequence"][0]),
            arm_error_rad=error,
        )
        peak = np.max(np.abs(error))
        if previous is not None and previous.command.arm_qpos is not None:
            prior = previous.command.arm_qpos - measured
            attempt.arm_tracking.update(previous_command_id=previous.command_id, previous_arm_error_rad=prior)
            peak = max(peak, np.max(np.abs(prior)))
        limit = self.arm_config.max_tracking_error_deg
        if limit is not None and peak > math.radians(limit) + 1e-9:
            self.motion.stop_signal.set()
            raise commands.OperationCancelled(f"arm tracking error {math.degrees(peak):.3f}° exceeds {limit:g}°")
        if command.hand_qpos is not None:
            attempt.observe_hand(state.hand)
            self._check_step(attempt, state)

    def _submit_command(self, attempt: commands.CommandSubmission, initial_state: RobotState | None) -> bool:
        command = attempt.command
        # 先校验全部请求，避免手部目标被拒时已经发布机械臂目标。
        arm = self.arm
        if not self.connected or arm is None:
            raise commands.RobotError("arm device unavailable")
        hand = self.hand if command.hand_qpos is not None else None
        if command.hand_qpos is not None and (hand is None or not hand.is_connected):
            self.motion.stop_signal.set()
            self.check_health()
            raise commands.RobotError("hand device unavailable")
        if not command.arm_hold:
            self._check_position(attempt, initial_state)

        publish_by_ns = self._publication_deadline(attempt, hand)
        if publish_by_ns is None:
            return False

        # 邮箱发布后可能只完成臂侧提交。任何异常都要停止运动并保留现场。
        with self.motion.stop_on_error():
            attempt.stage = "arm_publication"
            attempt.arm_published_ns = arm.submit(
                command, command_id=attempt.command_id, expires_ns=attempt.arm_expires_ns, publish_by_ns=publish_by_ns
            )
            if command.hand_qpos is not None:
                assert hand is not None and attempt.hand_feedback_timestamp_ns is not None
                attempt.stage = "hand_submission"
                code = hand.submit(
                    command.hand_qpos,
                    feedback_timestamp_ns=attempt.hand_feedback_timestamp_ns,
                    deadline_ns=attempt.submit_by_ns,
                    check_abort=self.check_motion_allowed,
                    attempt=attempt,
                )
                attempt.hand_confirmed_ns = time.monotonic_ns()
                if code == OVERCURRENT_WARNING_CODE and not self.motion.hand_safety.warn_only.value:
                    raise commands.HandOvercurrent(f"XHand command reported overcurrent (code={code})")
                # RPC 核实回包后，控制线程仍可能被切走。以本次实际确认时刻裁定。
                if attempt.hand_confirmed_ns >= attempt.submit_by_ns:
                    raise commands.HandReplyLate(attempt.hand_confirmed_ns, attempt.submit_by_ns)
            attempt.stage = "runtime_postcheck"
            self.check_motion_allowed()
            return True

    def _publication_deadline(self, attempt: commands.CommandSubmission, hand: XHandProcess | None) -> int | None:
        """给手部 RPC 预留时间。新反馈不能延长本拍已消费样本的有效期。"""
        with self.motion.stop_on_error():
            publish_by_ns = attempt.submit_by_ns
            if hand is not None:
                attempt.stage = "hand_feedback"
                assert attempt.hand_feedback_timestamp_ns is not None
                stamp = attempt.hand_feedback_timestamp_ns
                attempt.observe_hand(self.read_hand())
                attempt.submit_by_ns = min(attempt.submit_by_ns, self._hand_feedback_deadline_ns(stamp))
                publish_by_ns = attempt.submit_by_ns - self.hand_config.submission_budget_ns
            attempt.stage = "runtime_precheck"
            self.check_motion_allowed()

        if hand is not None:
            fits = hand.submission_fits(attempt.submit_by_ns)
            # 反馈缺口仍可在发布前转入保持，因此留在触发停机的异常范围之外。
            if stamp <= hand.feedback_after_ns:
                attempt.stage = "hand_feedback"
                raise commands.HandFeedbackGap(
                    "fresh XHand feedback pending after discarded read or unconfirmed submission"
                )
            if not fits:
                attempt.stage = "insufficient_budget"
                return None
        return publish_by_ns

    def send_hand_home(self, *, feedback_timestamp_ns: int, deadline_ns: int, check_abort) -> None:
        """提交入口已验证的固定 HOME 目标。"""
        if not self.connected or self.hand is None or not self.hand.is_connected or self.hand_home_qpos is None:
            raise commands.RobotError("hand device unavailable")
        # 回调负责完整故障与取消检查；反馈和期限仍在实际发送前独立检查。
        check_abort()
        if feedback_timestamp_ns <= self.hand.strict_after_ns:
            raise commands.FeedbackUnavailable(
                "HOME requires fresh XHand feedback after discarded read or unconfirmed submission"
            )
        feedback_deadline_ns = self._hand_feedback_deadline_ns(feedback_timestamp_ns)
        if time.monotonic_ns() >= deadline_ns:
            raise commands.HomeTimeout("hand HOME budget exhausted before submission")
        tor_max = tuple(min(value, HAND_HOME_OUTPUT_LIMIT) for value in self.hand_config.tor_max)
        code = self.hand.submit(
            self.hand_home_qpos,
            mode="direct",
            tor_max=tor_max,
            feedback_timestamp_ns=feedback_timestamp_ns,
            deadline_ns=min(deadline_ns, feedback_deadline_ns),
            check_abort=check_abort,
        )
        if code == OVERCURRENT_WARNING_CODE:
            raise commands.HandOvercurrent("hand_home_overcurrent")

    def hold_hand(self, *, deadline_ns: int | None, check_abort: Callable[[], None]) -> int | None:
        """返回流式保持的回执确认时间。反馈中断时等下一帧。"""
        with self.motion.stop_on_error():
            if self.hand is None:
                raise commands.RobotError("XHand unavailable for streaming hold")
            if self.hand.feedback_interrupted() or (
                deadline_ns is not None and not self.hand.submission_fits(deadline_ns)
            ):
                return None
            try:
                return self.hand.hold(mode="stream", deadline_ns=deadline_ns, check_abort=check_abort)
            except commands.HandFeedbackGap:
                check_abort()
                return None

    @staticmethod
    def _raise_stop_errors(errors: list[tuple[str, BaseException]]) -> None:
        # 可恢复的取消不能遮住随后发现的设备或停稳故障。
        errors.sort(key=lambda item: isinstance(item[1], commands.OperationCancelled))
        raise_cleanup_errors("robot", errors)

    def _stop_devices(
        self, mode: Literal["hold", "standby", "home", "close"], errors: list[tuple[str, BaseException]]
    ) -> None:
        """先通知臂停止，再保持手，最后等臂停稳。关闭时允许部分设备尚未连接。"""
        self.motion.stop_signal.set()
        hand = self.hand
        if mode != "home" and hand is not None and (mode != "close" or hand.is_connected):
            with self.motion.cleanup_stage(errors, "hand_hold"):
                if self.motion.estop_request or self.motion.hand_safety.fault:
                    hand.check_error()
                    if mode == "close" and not self.motion.estop_request and hand.unconfirmed_hold:
                        raise commands.HandCommandUnconfirmed(hand.unconfirmed_hold)
                else:
                    try:
                        hand.hold(mode="hold")
                    except commands.HandOvercurrent:
                        hand.check_error()
                    except (
                        commands.FeedbackUnavailable,
                        commands.HandCommandUnconfirmed,
                        commands.CommandExpired,
                    ) as exc:
                        if mode != "standby" or not self.motion.hand_safety.hold_failed_ns.value:
                            raise
                        logger.warning("XHand 保持失败，%s", exc)

        def service_hand():
            if not errors:
                with self.motion.cleanup_stage(errors, "stop_service"):
                    self.service_feedback()

        if self.arm is not None and (mode != "close" or self.arm.needs_close_stop_confirmation):
            # HOME 将直接发送手部回位目标，等待臂停稳期间只服务反馈。
            service = service_hand if mode == "home" and self.hand_config.enabled else None
            with self.motion.cleanup_stage(errors, "arm_stop_confirm"):
                self.arm.wait_physical_stop(service=service)

    def stop(self, *, mode: Literal["hold", "standby", "home"] = "hold") -> None:
        """HOME 接管手部。交互待命允许保持失败，但必须确认臂停稳且设备健康。"""
        errors: list[tuple[str, BaseException]] = []
        self._stop_devices(mode, errors)
        self._raise_stop_errors(errors)
        if mode == "standby" and self.motion.hand_safety.hold_failed_ns.value:
            self.check_health()
            logger.warning(
                "XHand 保持%s，当前只读。检查物体支撑和设备状态，停稳后按 B 重新确认。",
                "写入未确认" if self.hand and self.hand.unconfirmed_hold else "未写入",
            )

    def service_idle(self):
        """待命和控制拍之间处理已请求的停止，再消费反馈。"""
        stop_requested = self.motion.stop_signal.is_set() or self.motion.emergency_signal.is_set()
        if stop_requested:
            need_hold = (
                self.hand is not None
                and self.hand.hold_confirmed_ns is None
                and not self.motion.estop_request
                and not self.motion.hand_safety.fault
            )
            if need_hold or (self.arm is not None and not self.arm.physical_stop_confirmed):
                self.stop(mode="standby")
        if self.connected:
            self.service_feedback()

    def close(self) -> None:
        """停机失败也要继续尝试关闭两台设备。"""
        if self.arm is None and self.hand is None:
            return
        errors: list[tuple[str, BaseException]] = []
        self._stop_devices("close", errors)
        hand = self.hand
        if hand is not None:
            with self.motion.cleanup_stage(errors, "hand_disconnect"):
                hand.disconnect()
            if hand.is_closed:
                self.hand = None

        if self.arm is not None:
            with self.motion.cleanup_stage(errors, "arm_close"):
                self.arm.close()
            if self.arm.is_closed:
                self.arm = None

        self.connected = False
        self._raise_stop_errors(errors)
