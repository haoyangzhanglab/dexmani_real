"""遥操作控制循环与单段示教录制。"""

import logging
import time
from collections.abc import Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING, cast

from dexmani_real.control.ik import IKReferenceError
from dexmani_real.data.raw import robot_recording_parameters
from dexmani_real.data.recorder import (
    EpisodeRecorder,
    format_recording_result,
)
from dexmani_real.robot.commands import (
    CommandExpired,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    OperationCancelled,
    RobotCommand,
)
from dexmani_real.runtime.observation import (
    VR_NEEDS,
    VR_RECORDING_NEEDS,
    Observation,
    arm_at_standstill,
    check_device_feedback,
    check_observation,
    initial_joint_issue,
    joints_sampled_since,
    read_observation,
)
from dexmani_real.runtime.operator_actions import handle_idle_keys, terminal_action
from dexmani_real.runtime.state import RunEndReason
from dexmani_real.teleop.tracking import (
    VR_RECOVERY_SAMPLES,
    StartPoseRejected,
    VRMotionTracker,
)
from dexmani_real.utils.timing import (
    INITIAL_STATE_TIMEOUT_S,
    next_tick_ns,
    record_optional_timing,
)

if TYPE_CHECKING:
    from dexmani_real.geometry.camera import CameraSnapshot

logger = logging.getLogger(__name__)


class TeleopLoop:
    def __init__(
        self,
        runtime_state,
        runtime,
        robot,
        *,
        task_label,
        sensors,
        controller,
        recording_dir,
        max_duration_s,
        keyboard,
        audio,
        timing=None,
    ):
        self.runtime_state = runtime_state
        self.runtime = runtime
        self.robot = robot
        self.sensors = sensors
        self.capture_needs = VR_RECORDING_NEEDS if recording_dir is not None else VR_NEEDS
        self.controller = controller
        self.recording_dir = recording_dir
        self.max_duration_s = max_duration_s
        self.task_label = task_label
        self.camera_snapshot: CameraSnapshot  # 录制模式在相机就绪后赋值。
        self.keyboard = keyboard
        self.audio = audio
        self.timing = timing
        self.quit_presses = 0

        self.episode_cancel_epoch: int | None = None  # None 表示当前无活动段；Recorder 仍可能在收尾。
        self.episode_vr_epoch: int | None = None
        self.control_dt_ns = controller.period_ns
        self.tracking = VRMotionTracker(
            controller.config, control_dt_ns=self.control_dt_ns, hand_enabled=runtime.hand.enabled, timing=timing,
        )
        self.vr_recovery_samples: int | None = None
        # 恢复期间，保持确认前没有可用于筛选新反馈的时间戳。
        self.vr_hold_since_ns: int | None = None

        self.recorder: EpisodeRecorder | None = None
        self.episode_index = 0
        self.pending_termination_reason: str | None = None
        self.termination_details: list[dict] = []
        self.errors: list[tuple[str, BaseException]] = []

    def run(self):
        motion = self.runtime_state.motion
        while not motion.quit_requested:
            self.robot.service_idle()
            if motion.estop_request:
                break
            self.keyboard.allow_start()
            commands, _ = self.keyboard.poll(timeout=0.005)
            if self.handle_terminal_keys(commands):
                continue
            epoch = handle_idle_keys(
                commands, self.keyboard, self.robot, self.runtime.environment,
                poll_operator=self.poll_terminal_keys, audio=self.audio,
            )
            if epoch is not None:
                self.run_episode(epoch)

    def run_episode(self, expected_cancel_epoch):
        """每次 B 开启一个独立试次。准备中断、控制失败与正常结束共用停止和收尾。"""
        motion = self.runtime_state.motion
        with self.keyboard.condition:  # 与按键线程中的 Q 确认串行。
            if not self.runtime_state.begin_trial(expected_cancel_epoch):
                return
            self.quit_presses = 0
        primary_failure = None
        try:
            self.recorder = None
            self.episode_cancel_epoch = expected_cancel_epoch
            self.episode_vr_epoch = self.sensors.channels.vr_connection_epoch.value
            logger.info("Teleop preparing")
            self.pending_termination_reason = None
            self.termination_details = []
            self.episode_index += 1
            if self.prepare_episode():
                self.control_loop()
        except BaseException as exc:
            primary_failure = exc
            # 主错误由会话边界报告；阻塞停止前仍须锁存中断并标记本段失败。
            if isinstance(exc, KeyboardInterrupt):
                motion.request_emergency_stop()
            self.request_episode_end("episode_failed", run_end_reason=RunEndReason.FAILED)
            raise
        finally:
            if self.pending_termination_reason is None:
                reason = RunEndReason.QUIT if motion.quit_requested else RunEndReason.CANCELLED
                self.request_episode_end("interrupted", run_end_reason=reason)
            self.end_episode(primary_failure)

    def prepare_episode(self) -> bool:
        try:
            if self.preparation_interrupted():
                return False

            self.robot.stop()
            # 各来源先于 writer 就绪；等待与资源初始化期间设备保持停止。
            if not self.wait_for_start_observation():
                return False
            if self.recording_dir is not None:
                runtime = self.runtime
                effective_parameters = {
                    **self.controller.recording_parameters(),
                    "max_duration_s": self.max_duration_s,
                    **robot_recording_parameters(runtime, action_mode="eef"),
                    "camera_config": asdict(runtime.camera),
                    "vr": asdict(runtime.vr),
                }
                self.recorder = EpisodeRecorder(
                    self.recording_dir, control_hz=runtime.teleop.control_hz, hand=self.robot.hand,
                )
                self.recorder.start(
                    task_label=self.task_label, collection_source="teleop",
                    camera_snapshot=self.camera_snapshot, effective_parameters=effective_parameters,
                )
                # writer 可能阻塞超过反馈 TTL，准备运动前重新等候新反馈。
                if not self.wait_for_start_observation(after_ns=time.monotonic_ns()):
                    return False

            def poll_prepare():
                if not self.poll_terminal_keys() and self.runtime_state.motion.accepts_operations:
                    self.check_vr_connection()

            self.robot.prepare_streaming(self.episode_cancel_epoch, poll_operator=poll_prepare)
            if not self.wait_for_start_observation():
                return False
            started_ns = self.runtime_state.admit_control(self.episode_cancel_epoch)
            if started_ns is None:
                if not self.preparation_interrupted():
                    self.request_episode_end("begin_unavailable")
                return False
            # 跳变后，上一条跟踪命令仅用于手部重锚定，机械臂保持单独续租。
            self.last_command: RobotCommand | None = None
            self.target_deadline_ns: int | None = None
            self.hold_reason: str | None = None
            self.episode_deadline_ns: int | None = (
                started_ns + int(self.max_duration_s * 1e9) if self.recording_dir is not None else None
            )
            logger.info("Teleop active")
            return True
        except FeedbackUnavailable as exc:
            if not self.preparation_interrupted():
                self.request_episode_end(str(exc))
        except OperationCancelled:
            if not self.preparation_interrupted():
                raise
        return False

    def preparation_interrupted(self) -> bool:
        self.robot.check_health()
        self.poll_terminal_keys()
        if self.pending_termination_reason is not None:
            return True
        if not self.runtime_state.motion.operation_current(self.episode_cancel_epoch):
            self.request_episode_end("preparation_cancelled")
            return True
        return not self.check_vr_connection()

    def wait_for_start_observation(self, *, after_ns: int | None = None) -> bool:
        deadline_ns = time.monotonic_ns() + int(INITIAL_STATE_TIMEOUT_S * 1e9)
        while not self.preparation_interrupted():
            row = read_observation(
                self.sensors.channels, self.robot, needs=self.capture_needs, include_visual_payloads=False,
            )
            self.robot.service_feedback(row)
            issues = self.observation_issues(row)
            issue = ("initial_observation_unavailable: " + "; ".join(issues)
                     if issues else initial_joint_issue(row, self.robot, after_ns))
            if self.preparation_interrupted():
                return False
            if time.monotonic_ns() >= deadline_ns:
                reason = issue or "initial_observation_timeout"
                logger.warning("本段未开始：%s；等待停止与收尾。", reason)
                self.request_episode_end(reason)
                return False
            if issue is None:
                return True
            time.sleep(0.005)
        return False

    def control_loop(self):
        """按控制频率采样，拍间继续处理停止和手部反馈中断。"""
        motion = self.runtime_state.motion
        next_control_ns = None
        # 请求结束时已置停止信号，由 run_episode 的 finally 统一保持手部并等待臂停稳。
        while self.pending_termination_reason is None:
            if not motion.estop_request and not self.check_vr_connection():
                return
            try:
                self.robot.service_feedback()
            except FeedbackUnavailable as exc:
                self.request_episode_end(str(exc))
            if motion.estop_request:
                self.request_episode_end("estop", run_end_reason=RunEndReason.ESTOP)
            if self.pending_termination_reason is not None:
                return
            if self.recorder is not None:
                self.recorder.check_error()

            timeout = 0.0 if motion.stop_signal.is_set() else 0.005
            if next_control_ns is not None:
                timeout = min(timeout, max(0.0, (next_control_ns - time.monotonic_ns()) / 1e9))
            events, stopped = self.keyboard.poll(timeout=timeout)
            self.handle_terminal_keys(events)
            if self.pending_termination_reason is not None:
                return
            if motion.cancel_epoch != self.episode_cancel_epoch:
                self.request_episode_end("operator_cancelled")
                return
            if stopped:
                self.robot.check_health()
                self.request_episode_end(self.robot.arm.stop_reason or "executor_stopped_unknown")
                return
            if motion.quit_requested:
                return

            if not self.check_vr_connection():
                continue
            now_ns = time.monotonic_ns()
            if self.record_duration_expired(now_ns) or motion.stop_signal.is_set():
                continue
            planned_ns = now_ns if next_control_ns is None else next_control_ns
            if now_ns >= planned_ns:
                next_control_ns = next_tick_ns(planned_ns, self.control_dt_ns, now_ns)
            try:
                self.run_control_tick(now_ns, planned_ns)
            except (StartPoseRejected, IKReferenceError, FeedbackUnavailable, CommandExpired, HandCommandUnconfirmed) as exc:
                self.request_episode_end(str(exc))
            except OperationCancelled as exc:
                # 先传播设备故障，再处理已入队的停止意图。
                self.robot.check_health()
                if not self.poll_terminal_keys() and motion.accepts_operations:
                    self.request_episode_end(self.robot.arm.stop_reason or f"control_interrupted: {exc}")

    def run_control_tick(self, now_ns: int, planned_ns: int):
        hand_pending = self.robot.hand_feedback_pending
        paused = self.vr_recovery_samples is not None
        waiting_for_hand = paused and self.vr_hold_since_ns is None
        if now_ns < planned_ns and (not hand_pending or waiting_for_hand):
            return  # 两拍之间只处理新发生的手部反馈中断。

        recorder = self.recorder
        timing = self.timing
        missed_slots = max(0, (now_ns - planned_ns) // self.control_dt_ns)
        if missed_slots > 0:
            if paused:
                self.vr_recovery_samples = 0
            elif recorder is not None and not hand_pending:
                recorder.mark_gap()
            if timing is not None:
                timing.add("control_miss", timestamp_ns=now_ns, scheduled_ns=planned_ns, slots=missed_slots)
        if self.target_deadline_ns is not None and now_ns >= self.target_deadline_ns:
            if timing is not None:
                timing.add("control_skip", timestamp_ns=now_ns, scheduled_ns=planned_ns, reason="target_expired")
            self.request_episode_end("target_expired")
            return
        if hand_pending:
            if not waiting_for_hand:
                self.pause_tracking(hand_feedback_lost=True)
            if timing is not None:
                timing.add("control_skip", timestamp_ns=now_ns, scheduled_ns=planned_ns, reason="hand_feedback_pending")
            if self.target_deadline_ns is not None:
                deadline = self.command_deadline(now_ns)
                if deadline is not None:
                    self.send_hold(deadline)
            return
        row = read_observation(self.sensors.channels, self.robot, needs=self.capture_needs)
        issues = self.observation_issues(row)
        if timing is not None:
            timing.record_vr_tick(row, planned_ns, issues)
        # 读取快照期间可能已断线，更新腕部基准和恢复计数前复核连接。
        if not self.check_vr_connection():
            return
        if paused and issues in (["vr_stale"], ["vr_unavailable"]):
            self.vr_recovery_samples = 0
        elif issues:
            self.request_episode_end("control_sources: " + "; ".join(issues))
            return
        elif not waiting_for_hand and self.accept_vr_observation(row):
            self.track(row)
            return
        if self.vr_recovery_samples is not None:
            deadline = self.command_deadline(row.control_timestamp_ns)
            if deadline is not None:
                # 跳变时立即制动。首条臂命令前的手部反馈中断只需保持手部。
                hold_arm = not paused or self.target_deadline_ns is not None
                self.send_hold(deadline if hold_arm else None)
        elif self.target_deadline_ns is not None:
            if recorder is not None:
                recorder.mark_gap()
            if timing is not None:
                timing.add("control_skip", timestamp_ns=now_ns, scheduled_ns=planned_ns, reason="vr_no_new_observation")

    def observation_issues(self, row: Observation) -> list[str]:
        now = time.monotonic_ns()
        issues = check_device_feedback(row, self.runtime, now_ns=now) + check_observation(
            row, self.runtime, self.capture_needs, now_ns=now,
        )
        if row.vr is not None and row.vr["connection_epoch"] != self.episode_vr_epoch:
            issues.append("vr_waiting_for_current_connection")
        return issues

    def pause_tracking(self, *, hand_feedback_lost: bool):
        if self.vr_recovery_samples is None:
            self.controller.clear()
            if self.recorder is not None:
                self.recorder.mark_gap()
        self.vr_recovery_samples = 0
        if hand_feedback_lost:
            # 腕姿跳变仍可沿用已提交的手部目标，反馈中断则须重新确认实测位置保持。
            self.last_command = None
            self.tracking.reset()
            self.vr_hold_since_ns = None

    def accept_vr_observation(self, row: Observation) -> bool:
        motion = self.tracking.update(row, active=self.vr_recovery_samples is None)
        if motion is None:
            if self.vr_recovery_samples is not None:
                self.vr_recovery_samples = 0
            return False
        if motion.jumped:
            self.pause_tracking(hand_feedback_lost=False)
            return False
        if self.vr_recovery_samples is None:
            return self.target_deadline_ns is not None or motion.new_wrist

        # 保持确认后，VR 必须更新，关节反馈允许与确认同刻。
        vr = cast(dict, row.vr)
        hold_ns = cast(int, self.vr_hold_since_ns)
        if (
            not motion.new_wrist or motion.pose_repeated or int(vr["recv_ts_ns"]) <= hold_ns
            or not arm_at_standstill(row, self.runtime)
            or not joints_sampled_since(row, hold_ns, hand_enabled=self.runtime.hand.enabled)
        ):
            self.vr_recovery_samples = 0
            return False
        self.vr_recovery_samples += 1
        return self.vr_recovery_samples >= VR_RECOVERY_SAMPLES

    def command_deadline(self, control_ns: int) -> int | None:
        """跟踪和保持在提交前都要检查取消、连接和新旧目标的时限。"""
        motion = self.runtime_state.motion
        if not motion.operation_current(self.episode_cancel_epoch) or motion.stop_signal.is_set():
            raise OperationCancelled("teleop cancelled before submission")
        now = time.monotonic_ns()
        if self.record_duration_expired(now) or not self.check_vr_connection():
            return None
        deadline = control_ns + int(self.runtime.teleop.target_max_age_s * 1e9)
        if now >= deadline or (self.target_deadline_ns is not None and now >= self.target_deadline_ns):
            self.request_episode_end("target_expired")
            return None
        return deadline

    def track(self, row: Observation):
        """从新 VR 观测求解目标，计算结束后复核来源。只有完整的跟踪提交写入 Raw。"""
        compute_start_ns = time.monotonic_ns()
        if self.controller.wrist is None:
            hand_target = self.last_command.hand_qpos if self.last_command is not None else None
            self.controller.reset(row, hand_target=hand_target)
        target = self.controller.compute_target(row, control_ns=compute_start_ns)
        if self.recorder is not None:
            self.recorder.check_error()
        if issues := self.observation_issues(row):
            raise FeedbackUnavailable("control_sources: " + "; ".join(issues))
        deadline = self.command_deadline(row.control_timestamp_ns)
        if deadline is None:
            return

        previous_deadline = self.target_deadline_ns
        recovering = self.vr_recovery_samples is not None
        command = target.command
        if target.reason != self.hold_reason:
            logger.info("Teleop %s", f"保持/等待：{target.reason}" if command is None else "恢复有效目标")
            self.hold_reason = target.reason
        if command is None:
            if recovering or previous_deadline is None:
                self.controller.clear()
                if recovering:
                    self.send_hold(deadline if previous_deadline is not None else None)
                return
            # 普通跟踪拒解时可重新提交旧目标，不能延长原租期。
            command, deadline = self.last_command, previous_deadline

        submission = self.submit(command, deadline)
        # 先保存提交事实。更新映射或语音提示失败也不会漏掉已提交的目标。
        if self.recorder is not None and (issue := self.recorder.append(row, submission)):
            self.request_episode_end(issue)
            return
        self.controller.commit(submission, target)
        self.last_command = command
        if recovering:
            self.vr_recovery_samples = None
            self.vr_hold_since_ns = None
            logger.info("VR 跟踪恢复，已按实测位姿重新锚定。")
            if self.timing is not None:
                self.timing.add("vr_resumed", vr_sequence_id=cast(dict, row.vr)["sequence_id"])
        elif previous_deadline is None:
            logger.info("Teleop first target submitted")
            self.audio.play("begin")

    def submit(self, command: RobotCommand, deadline_ns: int):
        # 等待邮箱、SDK 写入和回执也占用旧目标的剩余时间。新目标单独计时。
        previous = self.target_deadline_ns
        submission = self.robot.send_action(
            command, expires_ns=min(previous, deadline_ns) if previous is not None else deadline_ns,
            arm_expires_ns=deadline_ns, on_failure=self.record_submission_failure,
        )
        self.target_deadline_ns = deadline_ns
        return submission

    def send_hold(self, arm_deadline_ns: int | None):
        hand_deadline_ns = self.target_deadline_ns
        if arm_deadline_ns is not None:
            # 臂已发布新目标，配对的手部保持仍须在本次提交的原期限内确认。
            hand_deadline_ns = self.submit(RobotCommand(arm_hold=True), arm_deadline_ns).expires_ns
        # 机械臂持续续租；手部只在没有可沿用的指令时确认一次位置保持。
        if self.vr_hold_since_ns is not None:
            return
        if self.runtime.hand.enabled and self.last_command is None:
            if self.robot.hand_feedback_pending:
                return
            if not self.robot.hold_hand(deadline_ns=hand_deadline_ns, check_abort=self.robot.check_motion_allowed):
                raise FeedbackUnavailable("XHand position hold not confirmed")
        self.vr_hold_since_ns = time.monotonic_ns()

    def record_submission_failure(self, event: dict) -> None:
        recorder = self.recorder
        if recorder is not None:
            recorder.submission_failures.append(event)
        else:
            self.termination_details.append(event)
            logger.error("遥操作试次 %d 提交故障：%s", self.episode_index, event)

    def record_duration_expired(self, now_ns: int) -> bool:
        if self.episode_deadline_ns is None or now_ns < self.episode_deadline_ns:
            return False
        self.request_episode_end("max_record_duration", run_end_reason=RunEndReason.DURATION_COMPLETE)
        return True

    def end_episode(self, primary_failure: BaseException | None):
        motion = self.runtime_state.motion
        with motion.cleanup_stage(self.errors, "stop", primary=primary_failure):
            self.robot.stop()
        with motion.cleanup_stage(self.errors, "control_reset", primary=primary_failure):
            self.tracking.reset()
            self.vr_hold_since_ns = None
            self.vr_recovery_samples = None
            self.controller.clear()

        try:
            if primary_failure is not None:
                return
            if self.errors:
                raise self.errors[0][1]
            finalized = self.runtime_state.finish_while_stopped(
                self.recorder, self.pending_termination_reason,
                poll_operator=self.poll_terminal_keys, service_feedback=self.robot.service_feedback,
            )
            if finalized:
                self.play_recording_result()
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                motion.request_emergency_stop()
            self.request_episode_end("episode_finalize", run_end_reason=RunEndReason.FAILED)
            raise
        finally:
            self.episode_cancel_epoch = None
            self.episode_vr_epoch = None

        level, text = format_recording_result(self.recorder.result() if self.recorder is not None else None)
        status = "结束" if finalized else "控制结束，资源收尾未完成"
        logger.log(level, "Teleop 本段%s\nEnd reason: %s\nDetails: %s\n%s",
                   status, self.pending_termination_reason, self.termination_details, text)
        if finalized and motion.accepts_operations:
            logger.info("停止流程已完成；遥操作控制锚点已清空。检查上方结束原因及录制结果后按 B 开始新段。")

    def play_recording_result(self):
        completion = self.recorder.completion if self.recorder is not None else None
        if (completion is None or self.runtime_state.motion.estop_request
                or completion.reason not in {"operator", "quit", "duration_complete"}):
            return
        if not completion.save:
            self.audio.play("discard")
        elif completion.raw["status"] == "published" and completion.raw["recording_truncated_reason"] is None:
            self.audio.play("save")

    def request_episode_end(self, reason, *, run_end_reason=RunEndReason.CANCELLED):
        """立即请求停止。只记录首个结束原因，后续失败可升级一次。"""
        motion = self.runtime_state.motion
        motion.stop_signal.set()
        failed = run_end_reason is RunEndReason.FAILED
        current = self.pending_termination_reason
        if current is not None and (not failed or current == RunEndReason.FAILED):
            return
        self.pending_termination_reason = run_end_reason.value
        self.termination_details.append({"stage": "termination", "reason": reason})
        if self.timing is not None:
            record_optional_timing(
                self.timing, "episode_end", outcome=run_end_reason.value, reason=reason,
                on_secondary_interrupt=motion.request_emergency_stop if failed else None,
            )
        logger.info("请求结束本段：%s（%s）。", run_end_reason.value, reason)

    def poll_terminal_keys(self) -> bool:
        return self.handle_terminal_keys(self.keyboard.poll(timeout=0)[0])

    def check_vr_connection(self) -> bool:
        if self.sensors.channels.vr_connection_epoch.value == self.episode_vr_epoch:
            return True
        self.request_episode_end("vr_disconnected")
        return False

    def handle_quit_key(self) -> bool:
        """确认退出时在按键线程请求停止，并接纳 Q 事件。"""
        if not self.runtime_state.motion.accepts_operations:
            return False
        self.quit_presses += 1
        if self.quit_presses == 2:
            self.runtime_state.motion.request_quit()
            return True
        self.audio.play("quit")
        logger.info("准备退出遥操作，再按一次 Q 保存并退出。")
        return False

    def handle_terminal_keys(self, commands: Sequence[str]) -> bool:
        action = terminal_action(commands)
        if action is None:
            return False
        reason, detail = action
        motion = self.runtime_state.motion
        if reason is RunEndReason.ESTOP:
            self.audio.play("emergency")
        elif motion.estop_request or (motion.quit_requested and reason is not RunEndReason.QUIT):
            return True
        if self.episode_cancel_epoch is not None:
            self.request_episode_end(detail, run_end_reason=reason)
        return True
