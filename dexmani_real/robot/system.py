"""父进程编排臂手动作，各设备的 SDK 由独立子进程持有。"""

import time
from collections.abc import Callable
from typing import Literal, cast

import numpy as np

from dexmani_real.geometry.robot_model import validate_arm_target, validate_hand_target
from dexmani_real.robot.authority import MotionAuthority
from dexmani_real.robot.commands import (
    CommandSubmission,
    FeedbackUnavailable,
    HomeTimeout,
    OperationCancelled,
    RobotCommand,
    RobotError,
)
from dexmani_real.robot.state import RobotState
from dexmani_real.robot.xarm7.process import ArmProcess
from dexmani_real.robot.xhand.feedback import OVERCURRENT_WARNING_CODE
from dexmani_real.robot.xhand.process import XHandProcess
from dexmani_real.utils.log import raise_cleanup_errors
from dexmani_real.utils.timing import (
    INITIAL_STATE_TIMEOUT_S,
    optional_diagnostic,
    record_optional_timing,
    sample_is_fresh,
)

HAND_HOME_OUTPUT_LIMIT = 150


class Robot:
    def __init__(
        self,
        arm_config,
        hand_config,
        *,
        motion: MotionAuthority,
        check_services: Callable[[], None] | None = None,
        timing=None,
        defer_hand_crc: bool = True,
    ):
        self.arm_config, self.hand_config = arm_config, hand_config
        self.arm_lower = np.asarray(arm_config.joint_limit_lower, dtype=np.float64)
        self.arm_upper = np.asarray(arm_config.joint_limit_upper, dtype=np.float64)
        self.hand_lower = np.array(hand_config.qpos_min_rad, dtype=np.float64, copy=True)
        self.hand_upper = np.array(hand_config.qpos_max_rad, dtype=np.float64, copy=True)
        self.hand_home_qpos = hand_config.home_qpos_rad
        self.hand_home_qpos.setflags(write=False)
        self.motion = motion
        self.check_services = check_services
        self.timing = timing
        self.defer_hand_crc = defer_hand_crc
        self.arm: ArmProcess | None = None
        self.hand: XHandProcess | None = None
        self.connected = False
        self.hand_hold_overcurrent = False
        self.home_collision_model = None  # 配置在会话内固定；仅 HOME 按需构造。

    def check_health(self) -> None:
        """传播 owner 和已接入服务的故障；普通停止期间仍可轮询。"""
        if self.arm is not None:
            self.arm.check_error()
        if self.hand is not None:
            self.hand.check_error()
        if self.check_services is not None:
            self.check_services()

    def check_motion_allowed(self) -> None:
        """健康检查先于流式提交的停止和急停检查。"""
        self.check_health()
        if self.motion.stop_signal.is_set() or self.motion.emergency_signal.is_set():
            reason = self.arm.stop_reason if self.arm is not None else None
            raise OperationCancelled(reason or "device operation cancelled")

    def operation_cancelled(self, epoch: int, poll_operator: Callable[[], bool] | None = None) -> bool:
        """先检查设备与外部服务。本代操作可在普通停止期间继续准备或回位。"""
        self.check_health()
        return (poll_operator is not None and poll_operator()) or not self.motion.operation_current(epoch)

    def connect(self, *, tactile_channels: tuple[str, ...] = ()):
        if self.arm is not None or self.hand is not None:
            raise RobotError("robot still owns devices; close the old connection before reconnecting")
        cancel_epoch = self.motion.cancel_epoch

        def cancelled():
            return self.operation_cancelled(cancel_epoch) or self.motion.stop_signal.is_set()

        # 各运行入口的 finally 统一关闭设备，也覆盖部分连接失败。
        if cancelled():
            raise OperationCancelled("robot startup cancelled")
        self.arm = ArmProcess(
            self.arm_config, motion=self.motion, timing=self.timing.arm if self.timing is not None else None
        )
        self.arm.connect(check_services=self.check_services)
        if cancelled():
            raise OperationCancelled("robot startup cancelled before hand connection")
        if self.hand_config.enabled:
            self.hand = XHandProcess(
                self.hand_config,
                tactile_channels=tactile_channels,
                defer_crc=self.defer_hand_crc,
                timing=self.timing.hand_feedback if self.timing is not None else None,
                motion=self.motion,
            )
            self.hand.hold_tor_max = self.hand_config.tor_max
            self.hand.connect(cancel_requested=cancelled)
            self.hand_hold_overcurrent = False
        self.connected = True

        # 读取首帧前后都要检查取消和超时，快照本身可能需要等待。
        deadline_ns = time.monotonic_ns() + int(INITIAL_STATE_TIMEOUT_S * 1e9)

        def check_wait():
            if cancelled():
                raise OperationCancelled("robot initial feedback acquisition cancelled")
            if time.monotonic_ns() >= deadline_ns:
                raise RobotError("robot initial feedback acquisition timed out")

        while True:
            check_wait()
            state = self.read_state()
            check_wait()
            if not state.feedback_issues(self.arm_config, self.hand_config) and not self.hand_feedback_pending:
                return
            time.sleep(0.005)

    def calibrate_tactile(self, *, cancel_epoch: int, poll_operator: Callable[[], bool] | None = None) -> bool:
        if self.hand is None:
            raise RobotError("XHand unavailable for tactile calibration")

        def cancelled():
            return self.operation_cancelled(cancel_epoch, poll_operator)

        if cancelled():
            raise OperationCancelled("tactile calibration cancelled before stopping")
        self.stop()
        if cancelled():
            raise OperationCancelled("tactile calibration cancelled after stopping")
        return self.hand.calibrate_tactile(cancel_requested=cancelled)

    def read_hand(self) -> np.ndarray | None:
        """消费 owner 的最新共享帧，保留原始来源时间。"""
        return self.hand.latest_feedback() if self.hand is not None else None

    @property
    def hand_feedback_pending(self) -> bool:
        """读 CRC 尚未恢复，或写入结果未明确后尚无有效关节反馈。"""
        hand = self.hand
        return hand is not None and hand.feedback_timestamp_ns <= self.hand_feedback_after_ns

    @property
    def hand_feedback_after_ns(self) -> int:
        return self.hand.feedback_after_ns if self.hand is not None else 0

    def read_state(self) -> RobotState:
        """消费来源时间不变的反馈缓存，不执行硬件查询。"""
        if not self.connected or self.arm is None:
            raise RobotError("robot is not connected")
        try:
            return RobotState(self.arm.snapshot(), self.read_hand())
        except BaseException:
            # 快照本身失败时没有帧能交给 service_feedback，必须在这里通知设备停止。
            self.motion.stop_signal.set()
            raise

    def service_feedback(self, snapshot: RobotState | None = None) -> None:
        """刚读取臂手快照时沿用该帧。拍间只检查臂状态并消费手部反馈。"""
        try:
            if snapshot is None:
                if self.arm is not None:
                    self.arm.check_error()
                frame = self.read_hand()
            else:
                # read_state 读取时已检查两个设备进程及其故障通道。
                frame = snapshot.hand
            if self.check_services is not None:
                self.check_services()
            if frame is not None and not self.motion.stop_signal.is_set():
                self._hand_feedback_deadline_ns(int(frame["timestamp_ns"][0]))
        except BaseException:
            self.motion.stop_signal.set()
            raise

    def _hand_feedback_deadline_ns(self, stamp: int) -> int:
        # 命令沿用控制进程已消费的关节样本期限。
        if not sample_is_fresh(stamp, self.hand_config.feedback_max_age_s, time.monotonic_ns()):
            raise FeedbackUnavailable("current hand feedback unavailable/stale")
        return stamp + int(self.hand_config.feedback_max_age_s * 1e9)

    def prepare_streaming(self, cancel_epoch, *, poll_operator=None):
        def service():
            interrupted = poll_operator is not None and poll_operator()
            self.service_feedback()
            return interrupted

        # VR 断线会结束本轮，但不会像按键一样撤销 epoch。不能让 prepare 清掉这次停止。
        if service() or not self.motion.operation_current(cancel_epoch):
            raise OperationCancelled("cancelled before streaming preparation")
        cast(ArmProcess, self.arm).prepare(cancel_epoch, service=service)
        self.check_motion_allowed()

    def send_action(
        self,
        command: RobotCommand,
        *,
        expires_ns: int,
        arm_expires_ns: int | None = None,
        on_failure: Callable[[dict], None] | None = None,
    ) -> CommandSubmission:
        """返回本次完整提交的回执，失败时记录各设备已发生的副作用。"""
        attempt = CommandSubmission(
            time.monotonic_ns(),
            expires_ns,
            command,
            arm_expires_ns=expires_ns if arm_expires_ns is None else arm_expires_ns,
        )
        try:
            try:
                self._submit_command(attempt)
                attempt.stage = "complete"
            finally:
                if self.timing is not None:
                    self._trace_submission(attempt)
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                self.motion.request_emergency_stop()
            # 异步中断可能发生在邮箱更新和返回发布时间之间。
            if (
                attempt.stage == "arm_publication"
                and attempt.arm_published_ns is None
                and not isinstance(exc, Exception)
            ):
                attempt.arm_publication_uncertain = True
            if on_failure is not None:
                with optional_diagnostic(
                    "submission failure event", on_secondary_interrupt=self.motion.request_emergency_stop
                ):
                    on_failure(attempt.failure_event(exc))
            raise
        return attempt

    def _trace_submission(self, attempt: CommandSubmission):
        """用实际发布和写入回执填充诊断，避免在臂手提交之间处理日志。"""
        accepted = attempt.stage == "complete"
        interrupted = None if accepted else self.motion.request_emergency_stop
        finished_ns = time.monotonic_ns()
        # 进入提交阶段后仍可能在 SDK 调用前取消，此时没有手部发送事件。
        writes = attempt.hand_writes
        if writes:
            hand = cast(XHandProcess, self.hand)
            record_optional_timing(
                self.timing,
                "hand_send",
                timestamp_ns=hand.send_started_ns,
                finished_ns=writes[-1].reply_ns,
                arm_published_ns=attempt.arm_published_ns,
                succeeded=attempt.hand_confirmed,
                on_secondary_interrupt=interrupted,
            )
        record_optional_timing(
            self.timing,
            "command_submit",
            timestamp_ns=attempt.attempt_ns,
            finished_ns=finished_ns,
            arm_published_ns=attempt.arm_published_ns,
            accepted=accepted,
            expires_ns=attempt.arm_expires_ns,
            hold=attempt.command.arm_hold,
            qpos=attempt.command.arm_qpos if attempt.arm_published_ns is not None else None,
            on_secondary_interrupt=interrupted,
        )

    def _submit_command(self, attempt: CommandSubmission) -> None:
        command = attempt.command
        # 先校验全部请求，避免手部目标被拒时已经发布机械臂目标。
        arm = None
        if command.arm_qpos is not None or command.arm_hold:
            arm = self.arm
            if not self.connected or arm is None:
                raise RobotError("arm device unavailable")
            if command.arm_qpos is not None:
                validate_arm_target(command.arm_qpos, self.arm_lower, self.arm_upper)

        hand = None
        if command.hand_qpos is not None:
            attempt.stage = "hand_validation"
            hand = self.hand
            if not self.connected or hand is None:
                raise RobotError("hand device unavailable")
            if not hand.is_connected:
                self.motion.stop_signal.set()
                hand.check_error()
                raise RobotError("hand device unavailable")
            hand_target = validate_hand_target(command.hand_qpos, self.hand_lower, self.hand_upper)
            attempt.stage = "hand_feedback"
            stamp = hand.feedback_timestamp_ns
            if stamp <= self.hand_feedback_after_ns:
                raise FeedbackUnavailable("fresh XHand feedback pending after CRC or unconfirmed submission")
            attempt.hand_feedback_timestamp_ns = stamp

        # CRC 待恢复时允许保持。反馈已过期或提交中途失败时则必须停机。
        try:
            publish_by_ns = attempt.expires_ns
            if hand is not None:
                publish_by_ns = min(publish_by_ns, self._hand_feedback_deadline_ns(stamp))
                attempt.hand_deadline_ns = publish_by_ns
            attempt.stage = "runtime_precheck"
            self.check_motion_allowed()
            if arm is not None:
                attempt.stage = "arm_publication"
                attempt.arm_published_ns = arm.submit(
                    command, expires_ns=attempt.arm_expires_ns, publish_by_ns=publish_by_ns
                )
            if hand is not None:
                attempt.stage = "hand_submission"
                hand.submit(
                    hand_target,
                    feedback_timestamp_ns=stamp,
                    deadline_ns=publish_by_ns,
                    check_abort=self.check_motion_allowed,
                    writes=attempt.hand_writes,
                )
                attempt.hand_confirmed = True
            attempt.stage = "runtime_postcheck"
            self.check_motion_allowed()
        except BaseException:
            self.motion.stop_signal.set()
            raise

    def send_hand_home(self, *, feedback_timestamp_ns: int, deadline_ns: int, check_abort) -> bool:
        """提交入口已验证的固定 HOME 目标，返回是否收到过流告警。"""
        if not self.connected or self.hand is None or not self.hand.is_connected:
            raise RobotError("hand device unavailable")
        # 回调负责完整故障与取消检查；反馈和期限仍在实际发送前独立检查。
        check_abort()
        if feedback_timestamp_ns <= self.hand_feedback_after_ns:
            raise FeedbackUnavailable("HOME requires fresh XHand feedback after CRC or unconfirmed submission")
        feedback_deadline_ns = self._hand_feedback_deadline_ns(feedback_timestamp_ns)
        if time.monotonic_ns() >= deadline_ns:
            raise HomeTimeout("hand HOME budget exhausted before submission")
        tor_max = tuple(min(value, HAND_HOME_OUTPUT_LIMIT) for value in self.hand_config.tor_max)
        code = self.hand.send_position(
            self.hand_home_qpos,
            tor_max=tor_max,
            feedback_timestamp_ns=feedback_timestamp_ns,
            deadline_ns=min(deadline_ns, feedback_deadline_ns),
            check_abort=check_abort,
        )
        return code == OVERCURRENT_WARNING_CODE

    def hold_hand(self, *, deadline_ns: int | None = None, check_abort=None) -> bool:
        """返回 SDK 是否确认保持。仅无告警的回执可开始停稳观测。"""
        if self.hand is None:
            return False
        code = self.hand.hold(deadline_ns=deadline_ns, check_abort=check_abort)
        if code is None:
            return False
        self.hand_hold_overcurrent = code == OVERCURRENT_WARNING_CODE
        return True

    @staticmethod
    def _raise_stop_errors(errors: list[tuple[str, BaseException]]) -> None:
        # 可恢复的取消不能遮住随后发现的设备或停稳故障。
        errors.sort(key=lambda item: isinstance(item[1], OperationCancelled))
        raise_cleanup_errors("robot", errors)

    def _stop_devices(self, mode: Literal["hold", "home", "close"]) -> list[tuple[str, BaseException]]:
        """先通知臂停止，再保持手，最后等臂停稳。关闭时允许部分设备尚未连接。"""
        self.motion.stop_signal.set()
        errors: list[tuple[str, BaseException]] = []
        if mode != "home" and self.hand is not None and self.hand.hold_tor_max is not None:
            with self.motion.cleanup_stage(errors, "hand_hold"):
                if (mode != "close" or self.hand.is_connected) and not self.hold_hand():
                    raise FeedbackUnavailable("XHand position hold not confirmed")

        def service_hand():
            if not errors:
                with self.motion.cleanup_stage(errors, "stop_service"):
                    self.service_feedback()

        if self.arm is not None and (mode != "close" or self.arm.needs_close_stop_confirmation):
            # HOME 将直接发送手部回位目标，等待臂停稳期间只服务反馈。
            service = service_hand if mode == "home" and self.hand_config.enabled else None
            with self.motion.cleanup_stage(errors, "arm_stop_confirm"):
                self.arm.wait_physical_stop(service=service)
        return errors

    def stop(self, *, before_home: bool = False) -> None:
        self._raise_stop_errors(self._stop_devices("home" if before_home else "hold"))

    def service_idle(self):
        """待命和控制拍之间处理已请求的停止，再消费反馈。"""
        stop_requested = self.motion.stop_signal.is_set() or self.motion.emergency_signal.is_set()
        if stop_requested and (
            (self.hand is not None and self.hand.hold_tor_max is not None)
            or (self.arm is not None and not self.arm.physical_stop_confirmed)
        ):
            self.stop()
        if self.connected:
            self.service_feedback()

    def close(self) -> None:
        """停机失败也要继续尝试关闭两台设备。"""
        if self.arm is None and self.hand is None:
            return
        errors = self._stop_devices("close")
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
        if self.timing is not None and hand is not None:
            with self.motion.cleanup_stage(errors, "close_timing"), optional_diagnostic("xhand_crc"):
                self.timing.add("xhand_crc", counts=hand.crc_counts)
        self._raise_stop_errors(errors)
