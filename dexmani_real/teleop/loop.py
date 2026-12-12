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
from dexmani_real.runtime.keyboard import TERMINAL_KEY_PRIORITY
from dexmani_real.runtime.lifecycle import TrialRecording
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
from dexmani_real.runtime.operator_actions import calibrate_tactile, operator_home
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
        control_dt_ns: int,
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
        self.control_dt_ns = control_dt_ns
        self.tracking = VRMotionTracker(runtime.teleop, hand_enabled=runtime.hand.enabled, timing=timing)
        self.vr_recovery_samples: int | None = None
        # 恢复期间，保持确认前没有可用于筛选新反馈的时间戳。
        self.vr_hold_since_ns: int | None = None

        self.recording = TrialRecording(runtime_state)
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
            key = next((key for key in commands if key in {"b", "h", "t"}), None)
            if key is None or (epoch := self.keyboard.accept_operation()) is None:
                continue
            if self.recording.recorder is not None:
                logger.warning("%s 仅限空闲时使用，请先结束当前段。", key.upper())
                continue
            if key == "b":
                self.run_episode(epoch)
                continue
            if key == "t":
                if not self.robot.hand_config.enabled:
                    logger.info("T ignored: hand is disabled")
                    continue
                logger.info("正在校准触觉，请保持五指无接触；S 或 Esc 可中断，按两次 Q 退出。")
                calibrate_tactile(self.robot, epoch, poll_operator=self.poll_terminal_keys)
                continue

            with motion.lock:
                if not motion.operation_current(epoch):
                    continue
                motion.stop_signal.set()
            if not self.poll_blocking_commands():
                logger.info("正在回初始位…")
                self.audio.play("home")
                if operator_home(self.robot, self.runtime.environment, epoch, poll_operator=self.poll_terminal_keys):
                    logger.info("已回初始位。")
                    self.audio.play("home_done")
            self.poll_blocking_commands()

    def run_episode(self, expected_cancel_epoch):
        """每次 B 开启一个独立试次。准备中断、控制失败与正常结束共用停止和收尾。"""
        motion = self.runtime_state.motion
        if not self.runtime_state.begin_trial(expected_cancel_epoch):
            return
        primary_failure = None
        try:
            self.recording = TrialRecording(self.runtime_state)
            self.episode_cancel_epoch = expected_cancel_epoch
            self.episode_vr_epoch = self.sensors.channels.vr_connection_epoch.value
            logger.info("Teleop preparing")
            self.pending_termination_reason = None
            self.termination_details = []
            self.episode_index += 1
            if not self.prepare_episode():
                return

            next_control_ns = None
            while True:
                # 即使上一拍已请求结束，也要先服务停止与设备故障。
                if not motion.estop_request and not self.check_vr_connection():
                    break
                try:
                    if motion.stop_signal.is_set():
                        self.robot.service_idle()
                    else:
                        self.robot.service_feedback()
                except FeedbackUnavailable as exc:
                    self.request_episode_end(str(exc))
                if motion.estop_request:
                    self.request_episode_end("estop", run_end_reason=RunEndReason.ESTOP)
                if self.pending_termination_reason is not None:
                    break
                if self.recording.recorder is not None:
                    self.recording.recorder.check_error()

                timeout = 0.005
                if next_control_ns is not None:
                    timeout = min(timeout, max(0.0, (next_control_ns - time.monotonic_ns()) / 1e9))
                events, stopped = self.keyboard.poll(timeout=timeout)
                self.handle_terminal_keys(events)
                if self.pending_termination_reason is not None:
                    break
                if motion.cancel_epoch != expected_cancel_epoch:
                    self.request_episode_end("operator_cancelled")
                    break
                if stopped:
                    self.handle_executor_stop()
                    break
                if motion.quit_requested:
                    break

                if not self.check_vr_connection():
                    continue
                now_ns = time.monotonic_ns()
                if self.record_duration_expired(now_ns) or motion.stop_signal.is_set():
                    continue
                hand_pending = self.robot.hand_feedback_pending
                planned_ns = now_ns if next_control_ns is None else next_control_ns
                if now_ns >= planned_ns:
                    next_control_ns = next_tick_ns(planned_ns, self.control_dt_ns, now_ns)
                self.run_control_tick(now_ns, planned_ns, hand_pending)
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
                self.recording.recorder = EpisodeRecorder(
                    self.recording_dir, control_hz=runtime.teleop.control_hz, hand=self.robot.hand,
                )
                self.recording.recorder.start(
                    task_label=self.task_label, collection_source="teleop",
                    camera_snapshot=self.camera_snapshot, effective_parameters=effective_parameters,
                )
                # writer 可能阻塞超过反馈 TTL，准备运动前重新等候新反馈。
                if not self.wait_for_start_observation(after_ns=time.monotonic_ns()):
                    return False

            def poll_prepare():
                if not self.poll_blocking_commands():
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
            self.robot.check_health()
            if (self.check_vr_connection()
                    and self.runtime_state.motion.operation_current(self.episode_cancel_epoch)):
                raise
            self.poll_blocking_commands()
            if self.pending_termination_reason is None:
                self.request_episode_end("preparation_cancelled")
        return False

    def preparation_interrupted(self):
        interrupted = self.poll_blocking_commands()
        if self.pending_termination_reason is not None:
            return True
        if interrupted or not self.runtime_state.motion.operation_current(self.episode_cancel_epoch):
            self.request_episode_end("preparation_cancelled")
            return True
        return not self.check_vr_connection()

    def wait_for_start_observation(self, *, after_ns: int | None = None) -> bool:
        deadline_ns = time.monotonic_ns() + int(INITIAL_STATE_TIMEOUT_S * 1e9)
        while not self.preparation_interrupted():
            self.robot.service_feedback()
            row = read_observation(
                self.sensors.channels, self.robot, needs=self.capture_needs, include_visual_payloads=False,
            )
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

    def run_control_tick(self, now_ns: int, planned_ns: int, hand_pending: bool):
        paused = self.vr_recovery_samples is not None
        waiting_for_hand = paused and self.vr_hold_since_ns is None
        if now_ns < planned_ns and (not hand_pending or waiting_for_hand):
            return  # 两拍之间只处理新发生的手部反馈中断。

        recorder = self.recording.recorder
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
                if recorder is not None and not paused:
                    recorder.mark_gap()
                self.controller.clear()
                self.last_command = None  # reset() will anchor the hand to measured qpos.
                self.tracking.reset()
                self.vr_recovery_samples = 0
                self.vr_hold_since_ns = None
            if timing is not None:
                timing.add("control_skip", timestamp_ns=now_ns, scheduled_ns=planned_ns, reason="hand_feedback_pending")
            if self.target_deadline_ns is not None:
                self.execute_control_step(now_ns)
            return
        row = read_observation(self.sensors.channels, self.robot, needs=self.capture_needs)
        issues = self.observation_issues(row)
        if timing is not None:
            vr = row.vr
            timing.add(
                "control_tick",
                timestamp_ns=row.control_timestamp_ns,
                scheduled_ns=planned_ns,
                observation_ns=row.observation_timestamp_ns,
                arm_feedback_ns=row.arm["timestamp_ns"][0],
                wrist_recv_ns=vr["wrist_recv_ts_ns"] if vr is not None else None,
                vr_recv_ns=vr["recv_ts_ns"] if vr is not None else None,
                vr_sequence_id=vr["sequence_id"] if vr is not None else None,
                wrist_sequence_id=vr["wrist_sequence_id"] if vr is not None else None,
                wrist_pos_m=vr["wrist_pos"] if vr is not None else None,
                wrist_quat_wxyz=vr["wrist_quat_wxyz"] if vr is not None else None,
                rejection_reason=", ".join(issues) if issues else None,
            )
        # 读取快照期间可能已断线，更新腕部基准和恢复计数前复核连接。
        if not self.check_vr_connection():
            return
        if paused and issues in (["vr_stale"], ["vr_unavailable"]):
            self.vr_recovery_samples = 0
        elif issues:
            self.request_episode_end("control_sources: " + "; ".join(issues))
            return
        elif not waiting_for_hand and self.accept_vr_observation(row):
            self.execute_control_step(row.control_timestamp_ns, row)
            return
        if self.vr_recovery_samples is not None:
            self.execute_control_step(row.control_timestamp_ns, begin_hold=not paused)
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

    def accept_vr_observation(self, row: Observation) -> bool:
        control_ns = row.control_timestamp_ns
        motion = self.tracking.update(row, self.control_dt_ns)
        if motion is None:
            if self.vr_recovery_samples is not None:
                self.vr_recovery_samples = 0
            return False
        new_wrist, same_hand, jumped = motion
        if jumped:
            if self.vr_recovery_samples is None:
                self.controller.clear()
                if self.recording.recorder is not None:
                    self.recording.recorder.mark_gap()
            self.vr_recovery_samples = 0
            self.tracking.repeat_since_ns = control_ns
            return False

        if self.vr_recovery_samples is None:
            if self.runtime.hand.enabled:
                self.tracking.check_repeat(row, same_hand)
            return self.target_deadline_ns is not None or new_wrist

        # 保持确认后，VR 必须更新，关节反馈允许与确认同刻。
        vr = cast(dict, row.vr)
        hold_ns = cast(int, self.vr_hold_since_ns)
        if (
            not new_wrist or same_hand or int(vr["recv_ts_ns"]) <= hold_ns
            or not arm_at_standstill(row, self.runtime)
            or not joints_sampled_since(row, hold_ns, hand_enabled=self.runtime.hand.enabled)
        ):
            self.vr_recovery_samples = 0
            return False
        self.vr_recovery_samples += 1
        self.tracking.repeat_since_ns = control_ns
        return self.vr_recovery_samples >= VR_RECOVERY_SAMPLES

    def solve_tracking_target(self, row: Observation, compute_start_ns: int):
        if self.controller.wrist is None:
            hand_target = self.last_command.hand_qpos if self.last_command is not None else None
            self.controller.reset(row, hand_target=hand_target)
        target = self.controller.compute_target(
            row, control_ns=compute_start_ns, on_secondary_interrupt=self.runtime_state.motion.request_emergency_stop,
        )
        # 求解期间写入线程可能失败，观测也可能过期。
        if self.recording.recorder is not None:
            self.recording.recorder.check_error()
        if issues := self.observation_issues(row):
            raise FeedbackUnavailable("control_sources: " + "; ".join(issues))
        return target

    def execute_control_step(self, control_ns: int, row: Observation | None = None, *, begin_hold=False):
        """跟踪拍先求解再复核观测，保持拍直接复核授权与期限。只有提交后的跟踪动作写入录制。"""
        recorder = self.recording.recorder
        motion = self.runtime_state.motion
        submission = None
        compute_start_ns = time.monotonic_ns()
        previous_deadline_ns = self.target_deadline_ns
        recovering = self.vr_recovery_samples is not None
        deadline_ns = control_ns + int(self.runtime.teleop.target_max_age_s * 1e9)

        def append_row():
            if recorder is None or submission is None:
                return
            if issue := recorder.append(row, submission):
                self.request_episode_end(issue)

        with self.recording.control_tick(append_row, self.errors):
            try:
                target = self.solve_tracking_target(row, compute_start_ns) if row is not None else None
                if not motion.operation_current(self.episode_cancel_epoch) or motion.stop_signal.is_set():
                    raise OperationCancelled("teleop cancelled before submission")
                now_ns = time.monotonic_ns()
                if self.record_duration_expired(now_ns):
                    return
                if now_ns >= deadline_ns or (previous_deadline_ns is not None and now_ns >= previous_deadline_ns):
                    self.request_episode_end("target_expired")
                    return
                if not self.check_vr_connection():
                    return

                command = target.command if target is not None else None
                if target is not None and target.reason != self.hold_reason:
                    logger.info("Teleop %s", f"保持/等待：{target.reason}" if command is None else "恢复有效目标")
                    self.hold_reason = target.reason
                # 仅正常跟踪可沿用旧目标，拒解不能延长其租期。
                if command is None and not recovering and previous_deadline_ns is not None:
                    command, deadline_ns = self.last_command, previous_deadline_ns
                if row is None or command is None:
                    if row is not None:
                        self.controller.clear()  # 首拍或恢复时拒解，下一拍重新锚定。
                    if recovering:
                        # 跳变立即制动；尚未给臂发过命令时，手部反馈中断只需保持手。
                        self.send_hold(deadline_ns if begin_hold or previous_deadline_ns is not None else None)
                    return

                submission = self.robot.send_action(
                    command, expires_ns=deadline_ns, on_failure=self.record_submission_failure,
                )
                self.controller.commit(submission, target)
                self.last_command = command
                self.target_deadline_ns = deadline_ns
                if recovering:
                    self.vr_recovery_samples = None
                    self.vr_hold_since_ns = None
                    logger.info("VR 跟踪恢复，已按实测位姿重新锚定。")
                    if self.timing is not None:
                        self.timing.add("vr_resumed", vr_sequence_id=cast(dict, row.vr)["sequence_id"])
                elif previous_deadline_ns is None:
                    logger.info("Teleop first target submitted")
                    self.audio.play("begin")
            except StartPoseRejected as exc:
                logger.warning("%s", exc)
                self.request_episode_end(str(exc))
            except (IKReferenceError, FeedbackUnavailable, CommandExpired, HandCommandUnconfirmed) as exc:
                self.request_episode_end(str(exc))
            except OperationCancelled as exc:
                # 先检查 SDK/worker 故障，再即时登记已入队的终止意图。
                interrupted = self.poll_blocking_commands()
                if self.pending_termination_reason is None and not interrupted:
                    self.handle_executor_stop(f"control_interrupted: {exc}")

    def send_hold(self, arm_deadline_ns: int | None):
        if arm_deadline_ns is not None:
            self.robot.send_action(
                RobotCommand(arm_hold=True), expires_ns=arm_deadline_ns, on_failure=self.record_submission_failure,
            )
            self.target_deadline_ns = arm_deadline_ns
        # 机械臂持续续租；手部只在没有可沿用的指令时确认一次位置保持。
        if self.vr_hold_since_ns is not None:
            return
        if self.runtime.hand.enabled and self.last_command is None:
            if self.robot.hand_feedback_pending:
                return
            if not self.robot.hold_hand(check_abort=self.robot.check_motion_allowed):
                raise FeedbackUnavailable("XHand position hold not confirmed")
        self.vr_hold_since_ns = time.monotonic_ns()

    def record_submission_failure(self, event: dict) -> None:
        recorder = self.recording.recorder
        if recorder is not None:
            recorder.submission_failures.append(event)
        else:
            self.termination_details.append(event)
            logger.error("遥操作试次 %d 提交故障：%s", self.episode_index, event)

    def handle_executor_stop(self, unknown_reason="executor_stopped_unknown"):
        self.robot.check_health()
        self.request_episode_end(self.robot.arm.stop_reason or unknown_reason)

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
            finalized = self.recording.finish_while_stopped(
                self.pending_termination_reason, poll_operator=self.poll_blocking_commands,
                service_feedback=self.robot.service_feedback,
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

        level, text = format_recording_result(self.recording.raw_result())
        status = "结束" if finalized else "控制结束，资源收尾未完成"
        logger.log(level, "Teleop 本段%s\nEnd reason: %s\nDetails: %s\n%s",
                   status, self.pending_termination_reason, self.termination_details, text)
        if finalized and motion.accepts_operations:
            logger.info("停止流程已完成；遥操作控制锚点已清空。检查上方结束原因及录制结果后按 B 开始新段。")

    def play_recording_result(self):
        completion = self.recording.completion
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

    def poll_blocking_commands(self):
        self.robot.check_health()
        return self.poll_terminal_keys() or not self.runtime_state.motion.accepts_operations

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
        key = next((key for key in TERMINAL_KEY_PRIORITY if key in commands), None)
        if key is None:
            return False
        motion = self.runtime_state.motion
        if key == "esc":
            motion.request_emergency_stop()
            self.audio.play_emergency()
            reason, detail = RunEndReason.ESTOP, "estop"
        elif motion.estop_request:
            return True
        elif key == "q":
            reason, detail = RunEndReason.QUIT, "quit"
        elif motion.quit_requested:
            return True
        else:
            reason, detail = RunEndReason.OPERATOR, "discard" if key == "d" else "stop"
        if self.episode_cancel_epoch is not None:
            self.request_episode_end(detail, run_end_reason=reason)
        return True
