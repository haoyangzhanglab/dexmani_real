"""父进程编排臂手动作，各设备的 SDK 由独立子进程持有。"""

import logging
import time
from collections.abc import Callable
from typing import Literal, cast

import numpy as np

from dexmani_real.devices.arm.process import ArmProcess
from dexmani_real.devices.authority import MotionAuthority
from dexmani_real.devices.commands import (
    CommandExpired,
    CommandStream,
    CommandSubmission,
    FeedbackUnavailable,
    HandReplyLate,
    HoldResult,
    HomeTimeout,
    OperationCancelled,
    RobotCommand,
    RobotError,
    check_target_steps,
    target_speeds,
)
from dexmani_real.devices.hand.feedback import OVERCURRENT_WARNING_CODE
from dexmani_real.devices.hand.process import XHandProcess
from dexmani_real.devices.state import RobotState
from dexmani_real.geometry.robot_model import validate_arm_target, validate_hand_target
from dexmani_real.utils.log import raise_cleanup_errors
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S, sample_is_fresh, sampling_clock_ns

HAND_HOME_OUTPUT_LIMIT = 150


class Robot:
    def __init__(
        self,
        arm_config,
        hand_config,
        *,
        motion: MotionAuthority,
        check_services: Callable[[], None] | None = None,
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
        self.defer_hand_crc = defer_hand_crc
        self.arm: ArmProcess | None = None
        self.arm_goal_takes: dict[int, int] = {}
        self.targets = CommandStream()
        self.target_speeds = target_speeds(arm_config, hand_config)
        self.hand: XHandProcess | None = None
        self.connected = False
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
        self.arm = ArmProcess(self.arm_config, motion=self.motion)
        self.arm_goal_takes = self.arm.io.goal_takes
        self.arm.connect(check_services=self.check_services)
        if cancelled():
            raise OperationCancelled("robot startup cancelled before hand connection")
        if self.hand_config.enabled:
            self.hand = XHandProcess(
                self.hand_config, tactile_channels=tactile_channels, defer_crc=self.defer_hand_crc, motion=self.motion
            )
            self.hand.connect(cancel_requested=cancelled)
        self.connected = True
        self._wait_initial_feedback(cancelled)

    def _wait_initial_feedback(self, cancelled: Callable[[], bool]) -> None:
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
            if not state.feedback_issue(self.arm_config, self.hand_config) and not self.hand_feedback_pending:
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
    def arm_hold_pending(self) -> bool:
        last = self.targets.last
        if last is None or not last.command.arm_hold:
            return False
        return self.arm is None or not self.arm.io.last_goal_taken()

    @property
    def hand_feedback_pending(self) -> bool:
        """丢弃读回包或写入结果未明确后，尚无有效关节反馈。"""
        hand = self.hand
        return hand is not None and hand.feedback_timestamp_ns <= self.hand_feedback_after_ns

    @property
    def hand_feedback_after_ns(self) -> int:
        return self.hand.feedback_after_ns if self.hand is not None else 0

    def read_state(self) -> RobotState:
        """消费来源时间不变的反馈缓存，不执行硬件查询。"""
        if not self.connected or self.arm is None:
            raise RobotError("robot is not connected")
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
                self.hand_feedback_deadline_ns(int(frame["timestamp_ns"][0]))

    def hand_feedback_deadline_ns(self, stamp: int | None = None) -> int:
        """当前控制进程已消费的关节样本期限。给定样本时固定使用其来源时间。"""
        if stamp is None:
            assert self.hand is not None
            stamp = self.hand.feedback_timestamp_ns
        if not sample_is_fresh(stamp, self.hand_config.feedback_max_age_s, time.monotonic_ns()):
            raise FeedbackUnavailable("current hand feedback unavailable/stale")
        return stamp + int(self.hand_config.feedback_max_age_s * 1e9)

    def prepare_streaming(self, cancel_epoch, *, control_hz: float, poll_operator=None):
        period_ns = sampling_clock_ns(control_hz)

        def service():
            interrupted = poll_operator is not None and poll_operator()
            self.service_feedback()
            return interrupted

        # VR 断线会结束本轮，但不会像按键一样撤销 epoch。不能让 prepare 清掉这次停止。
        if service() or not self.motion.operation_current(cancel_epoch):
            raise OperationCancelled("cancelled before streaming preparation")
        cast(ArmProcess, self.arm).prepare(cancel_epoch, service=service)
        self.check_motion_allowed()
        self.targets.period_ns = period_ns
        self.targets.last = None

    def send_action(
        self,
        command: RobotCommand,
        *,
        expires_ns: int,
        arm_expires_ns: int | None = None,
        initial_state: RobotState | None = None,
        on_failure: Callable[[dict], None] | None = None,
    ) -> CommandSubmission:
        """返回本次完整提交的回执，失败时记录各设备已发生的副作用。"""
        lease = expires_ns if arm_expires_ns is None else arm_expires_ns
        deadline = self.targets.limit(min(expires_ns, lease))
        attempt = CommandSubmission(time.monotonic_ns(), deadline, command, arm_expires_ns=lease)
        try:
            self._submit_command(attempt, initial_state)
            attempt.stage = "complete"
            self.targets.last = attempt
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                self.motion.request_emergency_stop()
            if on_failure is not None:
                try:
                    on_failure(attempt.failure_event(exc))
                except (Exception, KeyboardInterrupt) as error:
                    if isinstance(error, KeyboardInterrupt):
                        self.motion.request_emergency_stop()
                    logging.getLogger(__name__).exception("Could not record submission failure")
            raise
        return attempt

    def earliest_submission_ns(self, command: RobotCommand) -> int:
        """给调度器的拍内等待建议。首步和超过整拍预算的请求直接由提交入口裁定。"""
        previous = self.targets.last
        if previous is None or previous.command.hand_qpos is None:
            return 0
        assert previous.arm_published_ns is not None
        delta = command.joint_delta(previous.command.arm_qpos, previous.command.hand_qpos)
        required_ns = np.max(np.abs(delta) / self.target_speeds) * 1e9
        if not 0 < required_ns <= self.targets.period_ns + 1:
            return 0
        return previous.arm_published_ns + min(self.targets.period_ns, int(np.ceil(required_ns)))

    def _check_step(self, attempt: CommandSubmission, initial_state: RobotState | None) -> None:
        """首步和制动后从新鲜反馈起算，其余从上次完整提交起算，跳拍不累积额度。"""
        attempt.stage = "target_step"
        previous = self.targets.last
        dt_ns = self.targets.period_ns
        if dt_ns <= 0:
            raise OperationCancelled("control period not set before joint submission")
        if previous is None or previous.command.hand_qpos is None:
            # 交接和回放沿用刚核对的起点，提交时仍须检查时效。
            state = self.read_state() if initial_state is None else initial_state
            state.require_feedback(self.arm_config, self.hand_config)
            assert state.hand is not None
            arm, hand = state.arm["qpos"][0], state.hand["qpos"][0]
        else:
            assert previous.arm_published_ns is not None
            dt_ns = min(dt_ns, attempt.attempt_ns - previous.arm_published_ns)
            arm, hand = previous.command.arm_qpos, previous.command.hand_qpos
        delta = attempt.command.joint_delta(arm, hand)
        try:
            check_target_steps(delta, self.target_speeds, dt_s=dt_ns * 1e-9)
        except ValueError as exc:
            raise OperationCancelled(str(exc)) from exc

    def _validate_hand_command(self, attempt: CommandSubmission, initial_state: RobotState | None):
        attempt.stage = "hand_validation"
        hand = self.hand
        if hand is None:
            raise RobotError("hand device unavailable")
        if not hand.is_connected:
            self.motion.stop_signal.set()
            hand.check_error()
            raise RobotError("hand device unavailable")
        target = validate_hand_target(attempt.command.hand_qpos, self.hand_lower, self.hand_upper)
        self._check_step(attempt, initial_state)
        attempt.stage = "hand_feedback"
        stamp = hand.feedback_timestamp_ns
        if stamp <= hand.feedback_after_ns:
            raise FeedbackUnavailable("fresh XHand feedback pending after discarded read or unconfirmed submission")
        attempt.hand_feedback_timestamp_ns = stamp
        return hand, target, stamp

    def _submit_command(self, attempt: CommandSubmission, initial_state: RobotState | None) -> None:
        command = attempt.command
        # 先校验全部请求，避免手部目标被拒时已经发布机械臂目标。
        arm = self.arm
        if not self.connected or arm is None:
            raise RobotError("arm device unavailable")
        if command.arm_qpos is not None:
            validate_arm_target(command.arm_qpos, self.arm_lower, self.arm_upper)

        hand = None
        if command.hand_qpos is not None:
            hand, hand_target, stamp = self._validate_hand_command(attempt, initial_state)

        # 等待新反馈时允许保持。反馈已过期或提交中途失败时则必须停机。
        with self.motion.stop_on_error():
            publish_by_ns = attempt.expires_ns
            if hand is not None:
                hand_deadline_ns = min(publish_by_ns, self.hand_feedback_deadline_ns(stamp))
                attempt.hand_deadline_ns = hand_deadline_ns
                publish_by_ns = hand_deadline_ns - self.hand_config.submission_budget_ns
            attempt.stage = "runtime_precheck"
            self.check_motion_allowed()
            if hand is not None and time.monotonic_ns() >= publish_by_ns:
                raise CommandExpired("insufficient time for joint arm and hand submission")
            attempt.stage = "arm_publication"
            attempt.arm_published_ns = arm.submit(
                command, expires_ns=attempt.arm_expires_ns, publish_by_ns=publish_by_ns
            )
            if hand is not None:
                attempt.stage = "hand_submission"
                hand.submit(
                    hand_target,
                    feedback_timestamp_ns=stamp,
                    deadline_ns=hand_deadline_ns,
                    check_abort=self.check_motion_allowed,
                    writes=attempt.hand_writes,
                )
                attempt.hand_confirmed_ns = time.monotonic_ns()
                # RPC 核实回包后，控制线程仍可能被切走。以本次实际确认时刻裁定。
                if attempt.hand_confirmed_ns >= hand_deadline_ns:
                    raise HandReplyLate(attempt.hand_confirmed_ns, hand_deadline_ns)
            attempt.stage = "runtime_postcheck"
            self.check_motion_allowed()

    def send_hand_home(self, *, feedback_timestamp_ns: int, deadline_ns: int, check_abort) -> bool:
        """提交入口已验证的固定 HOME 目标，返回是否收到过流告警。"""
        if not self.connected or self.hand is None or not self.hand.is_connected:
            raise RobotError("hand device unavailable")
        # 回调负责完整故障与取消检查；反馈和期限仍在实际发送前独立检查。
        check_abort()
        if feedback_timestamp_ns <= self.hand_feedback_after_ns:
            raise FeedbackUnavailable(
                "HOME requires fresh XHand feedback after discarded read or unconfirmed submission"
            )
        feedback_deadline_ns = self.hand_feedback_deadline_ns(feedback_timestamp_ns)
        if time.monotonic_ns() >= deadline_ns:
            raise HomeTimeout("hand HOME budget exhausted before submission")
        tor_max = tuple(min(value, HAND_HOME_OUTPUT_LIMIT) for value in self.hand_config.tor_max)
        code = self.hand.submit(
            self.hand_home_qpos,
            mode="direct",
            tor_max=tor_max,
            feedback_timestamp_ns=feedback_timestamp_ns,
            deadline_ns=min(deadline_ns, feedback_deadline_ns),
            check_abort=check_abort,
        )
        return code == OVERCURRENT_WARNING_CODE

    def hold_hand(self, *, deadline_ns: int | None, check_abort: Callable[[], None]) -> HoldResult:
        """控制期间的手部保持始终服从取消和急停。停机收尾另走设备的 hold 请求。"""
        if self.hand is None:
            return HoldResult()
        return self.hand.hold(mode="stream", deadline_ns=deadline_ns, check_abort=check_abort)

    @staticmethod
    def _raise_stop_errors(errors: list[tuple[str, BaseException]]) -> None:
        # 可恢复的取消不能遮住随后发现的设备或停稳故障。
        errors.sort(key=lambda item: isinstance(item[1], OperationCancelled))
        raise_cleanup_errors("robot", errors)

    def _stop_devices(
        self, mode: Literal["hold", "home", "close"], errors: list[tuple[str, BaseException]]
    ) -> HoldResult | None:
        """先通知臂停止，再保持手，最后等臂停稳。关闭时允许部分设备尚未连接。"""
        self.motion.stop_signal.set()
        result = None
        hand = self.hand
        if mode != "home" and hand is not None and (mode != "close" or hand.is_connected):
            with self.motion.cleanup_stage(errors, "hand_hold"):
                result = hand.hold(mode="hold")
                if result.status == "overcurrent":
                    raise RobotError("XHand position hold reported overcurrent")
                if result.status == "unconfirmed":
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
        return result

    def stop(self, *, before_home: bool = False) -> HoldResult | None:
        """等待臂实测停稳，返回手部保持回执。无手或即将 HOME 时返回 None，失败抛出异常。"""
        errors: list[tuple[str, BaseException]] = []
        result = self._stop_devices("home" if before_home else "hold", errors)
        self._raise_stop_errors(errors)
        return result

    def service_idle(self):
        """待命和控制拍之间处理已请求的停止，再消费反馈。"""
        stop_requested = self.motion.stop_signal.is_set() or self.motion.emergency_signal.is_set()
        if stop_requested and (
            (self.hand is not None and self.hand.hold_result.status != "acknowledged")
            or (self.arm is not None and not self.arm.physical_stop_confirmed)
        ):
            self.stop()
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
