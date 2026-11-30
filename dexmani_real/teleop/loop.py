"""遥操作控制循环与单段示教录制。"""

import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from importlib.metadata import version
from math import acos, degrees
from typing import cast

import numpy as np

from dexmani_real.control.actions import StartPoseRejected
from dexmani_real.control.ik import IKReferenceError
from dexmani_real.data.raw import robot_recording_parameters
from dexmani_real.data.recorder import (
    EpisodeRecorder,
    format_recording_result,
)
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.robot.commands import (
    CommandExpired,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    HomeTimeout,
    OperationCancelled,
    RobotCommand,
)
from dexmani_real.robot.home import (
    HomeConfigurationError,
    HomePathRejected,
    home_robot,
)
from dexmani_real.runtime.lifecycle import TrialRecording
from dexmani_real.runtime.observation import (
    RAW_RECORDING_NEEDS,
    Observation,
    ObservationNeeds,
    check_device_feedback,
    check_observation,
    joints_sampled_since,
    read_observation,
)
from dexmani_real.runtime.state import INITIAL_STATE_TIMEOUT_S, RunEndReason
from dexmani_real.utils.timing import next_tick_ns, record_optional_timing

logger = logging.getLogger(__name__)

VR_RECOVERY_SAMPLES = 3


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
        self.capture_needs = (
            replace(RAW_RECORDING_NEEDS, vr=True)
            if recording_dir is not None else ObservationNeeds(vr=True)
        )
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
        self.next_tick_ns: int | None = None
        self.control_dt_ns = control_dt_ns
        self.previous_vr: dict | None = None
        self.wrist_control_ns: int
        self.hand_pose_since_ns: int | None = None
        self.vr_recovery_samples: int | None = None
        self.vr_hold_since_ns: int

        self.recording = TrialRecording(runtime_state)
        self.episode_deadline_ns: int | None = None
        self.episode_index = 0
        self.pending_termination_reason: str | None = None
        self.termination_details: list[dict] = []
        self.errors: list[tuple[str, BaseException]] = []

    def end_episode(self, primary_failure: BaseException | None):
        motion = self.runtime_state.motion
        with motion.cleanup_stage(self.errors, "stop"):
            self.robot.stop()
        with motion.cleanup_stage(self.errors, "control_reset"):
            self.previous_vr = None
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
        if (completion is None or completion.error is not None or self.runtime_state.motion.estop_request
                or completion.reason not in {"operator", "quit", "duration_complete"}):
            return
        if not completion.save:
            self.audio.play("discard")
        elif completion.raw["status"] == "published" and completion.raw["recording_truncated_reason"] is None:
            self.audio.play("save")

    def request_episode_end(
        self, reason, *, run_end_reason=RunEndReason.CANCELLED,
    ):
        """先请求停止并保留结束意图，资源收尾由 run_episode 的边界执行。"""
        self.runtime_state.motion.stop_signal.set()
        if self.pending_termination_reason is None or (
            run_end_reason is RunEndReason.FAILED and self.pending_termination_reason != "failed"
        ):
            self.pending_termination_reason = run_end_reason.value
            self.termination_details.append({"stage": "termination", "reason": reason})
            if self.timing is not None:
                record_optional_timing(
                    self.timing, "episode_end", outcome=self.pending_termination_reason, reason=reason,
                    on_secondary_interrupt=(
                        self.runtime_state.motion.request_emergency_stop if run_end_reason is RunEndReason.FAILED else None
                    ),
                )
            logger.info("请求结束本段：%s（%s）。", self.pending_termination_reason, reason)

    def poll_blocking_commands(self):
        self.robot.check_health()
        return self.poll_terminal_keys() or not self.runtime_state.motion.accepts_operations

    def poll_terminal_keys(self) -> bool:
        commands = self.keyboard.poll(timeout=0)[0]
        terminal = tuple(event for event in commands if event in ("esc", "q", "s", "c", "d"))
        if terminal:
            self.handle_commands(terminal)
        return bool(terminal)

    def check_vr_connection(self) -> bool:
        if self.sensors.channels.vr_connection_epoch.value == self.episode_vr_epoch:
            return True
        self.request_episode_end("vr_disconnected")
        return False

    def preparation_interrupted(self):
        if (self.poll_blocking_commands() or self.pending_termination_reason is not None
                or not self.runtime_state.motion.operation_current(self.episode_cancel_epoch) or not self.check_vr_connection()):
            if self.pending_termination_reason is None:
                self.request_episode_end("preparation_cancelled")
            return True
        return False

    def wait_for_start_observation(self, *, after_ns: int | None = None) -> bool:
        deadline_ns = time.monotonic_ns() + int(INITIAL_STATE_TIMEOUT_S * 1e9)
        while True:
            if self.preparation_interrupted():
                return False
            self.robot.service_feedback()
            row = read_observation(
                self.sensors.channels, self.robot, needs=self.capture_needs, include_visual_payloads=False,
            )
            issues = self.admit_observation(row)
            joints_ready = joints_sampled_since(row, after_ns, hand_enabled=self.runtime.hand.enabled)
            ready = not issues and joints_ready and not self.robot.hand_feedback_pending
            if time.monotonic_ns() >= deadline_ns:
                if issues:
                    reason = "initial_observation_unavailable: " + "; ".join(issues)
                elif ready:
                    reason = "initial_observation_timeout"
                else:
                    reason = "initial_joint_feedback_unavailable"
                logger.warning("本段未开始：%s；等待停止与收尾。", reason)
                self.request_episode_end(reason)
                return False
            if ready:
                return True
            time.sleep(0.005)

    def start_episode(self, expected_cancel_epoch) -> bool:
        if self.recording.recorder is not None:
            raise RuntimeError("previous capture still owns resources")
        recording = TrialRecording(self.runtime_state)
        if not self.runtime_state.begin_trial(expected_cancel_epoch):
            return False
        self.recording = recording
        self.episode_cancel_epoch = expected_cancel_epoch
        self.episode_vr_epoch = self.sensors.channels.vr_connection_epoch.value
        logger.info("Teleop preparing")
        self.pending_termination_reason = None
        self.termination_details = []
        self.episode_index += 1
        try:
            if self.preparation_interrupted():
                return False

            self.robot.stop()
            if self.preparation_interrupted():
                return False
            # 各来源先于 writer 就绪；等待与资源初始化期间设备保持停止。
            if not self.wait_for_start_observation() or self.preparation_interrupted():
                return False
            if self.recording_dir is not None:
                runtime = self.runtime
                retargeter = self.controller.hand_retargeter
                calibration = retargeter.calibration
                effective_parameters = {
                    "teleop": asdict(runtime.teleop),
                    "max_duration_s": self.max_duration_s,
                    **robot_recording_parameters(runtime, action_mode="eef"),
                    "camera_config": asdict(runtime.camera),
                    "vr": asdict(runtime.vr),
                    "vr_to_robot_rotation": self.controller.rotation.as_matrix().tolist(),
                    "hand_retargeting": asdict(retargeter.config),
                    "dex_retargeting_version": version("dex-retargeting"),
                    "hand_retargeting_calibration": {
                        "bone_lengths": calibration.bone_lengths.tolist(),
                        "palm_width": calibration.palm_width,
                    },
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
            if self.preparation_interrupted():
                return False

            def poll_prepare():
                if not self.poll_blocking_commands():
                    self.check_vr_connection()

            self.robot.prepare_streaming(self.episode_cancel_epoch, poll_operator=poll_prepare)
            if not self.wait_for_start_observation():
                return False
            if self.preparation_interrupted():
                return False
            started_ns = self.runtime_state.admit_control(self.episode_cancel_epoch)
            if started_ns is None:
                if not self.preparation_interrupted():
                    self.request_episode_end("begin_unavailable")
                return False
            self.last_command: RobotCommand | None = None
            self.target_deadline_ns: int | None = None
            self.hold_reason: str | None = None
            self.episode_deadline_ns = (
                started_ns + int(self.max_duration_s * 1e9) if self.recording_dir is not None else None
            )
            self.next_tick_ns = None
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

    def handle_operator_command(self, cmd: str):
        expected_cancel_epoch = None
        if cmd in {"b", "h", "t"}:
            expected_cancel_epoch = self.keyboard.accept_operation()
            if expected_cancel_epoch is None:
                return False
        if cmd == "esc":
            self.runtime_state.motion.request_emergency_stop()
            self.audio.play_emergency()
            if self.episode_cancel_epoch is not None:
                self.request_episode_end("estop", run_end_reason=RunEndReason.ESTOP)
            return True
        if self.runtime_state.motion.estop_request:
            return True

        if cmd == "q":
            if self.episode_cancel_epoch is not None:
                self.request_episode_end("quit", run_end_reason=RunEndReason.QUIT)
            return True
        if self.runtime_state.motion.quit_requested:
            return True
        if cmd in ("s", "c", "d"):
            if self.episode_cancel_epoch is not None:
                self.request_episode_end(
                    "discard" if cmd == "d" else "stop", run_end_reason=RunEndReason.OPERATOR,
                )
        elif cmd == "t":
            return self._calibrate_tactile(expected_cancel_epoch)
        elif cmd == "h":
            return self._run_home(expected_cancel_epoch)
        elif cmd == "b":
            if (self.episode_cancel_epoch is None
                    and self.runtime_state.motion.operation_current(expected_cancel_epoch)):
                self.run_episode(expected_cancel_epoch)
                return True
            return False
        return False

    def _calibrate_tactile(self, expected_cancel_epoch):
        if not self.runtime.hand.enabled:
            logger.info("T ignored: hand is disabled")
            return False
        if (
            self.episode_cancel_epoch is not None or self.recording.recorder is not None
            or not self.runtime_state.motion.operation_current(expected_cancel_epoch)
        ):
            logger.warning("T ignored: tactile calibration requires idle, no capture or preparation")
            return False
        try:
            logger.info("正在校准触觉，请保持五指无接触；S 或 Esc 可中断，按两次 Q 退出。")
            self.robot.calibrate_tactile(
                no_contact=True,
                cancel_epoch=expected_cancel_epoch,
                poll_operator=self.poll_terminal_keys,
            )
        except OperationCancelled as exc:
            self.robot.check_health()
            logger.info("%s", exc)
        return True

    def _run_home(self, expected_cancel_epoch):
        with self.runtime_state.motion.lock:
            if self.episode_cancel_epoch is not None or self.recording.recorder is not None:
                logger.warning("H ignored: 请先按 S 结束本段，再回初始位。")
                return True
            if not self.runtime_state.motion.operation_current(expected_cancel_epoch):
                logger.info("忽略已被停止指令撤销的 HOME。")
                return False
            self.runtime_state.motion.stop_signal.set()
        if not self.poll_blocking_commands():
            logger.info("正在回初始位…")
            self.audio.play("home")
            try:
                home_robot(
                    self.robot,
                    environment=self.runtime.environment,
                    cancel_epoch=expected_cancel_epoch,
                    poll_operator=self.poll_terminal_keys,
                )
            except (FeedbackUnavailable, HomeTimeout) as exc:
                # 组合 HOME 已完成停止收尾。
                interrupted = self.poll_blocking_commands()
                if interrupted or not self.runtime_state.motion.operation_current(expected_cancel_epoch):
                    logger.info("HOME cancelled: %s", exc)
                else:
                    logger.warning("本次 HOME 未完成：%s", exc)
            except OperationCancelled as exc:
                self.robot.check_health()
                if self.runtime_state.motion.operation_current(expected_cancel_epoch):
                    raise
                logger.info("HOME cancelled: %s", exc)
            except (HomeConfigurationError, HomePathRejected) as exc:
                self.robot.check_health()
                logger.warning("本次 HOME 未完成：%s", exc)
            else:
                logger.info("已回初始位。")
                self.audio.play("home_done")
        self.poll_blocking_commands()
        return True

    def handle_commands(self, commands: Sequence[str]):
        # 回调已登记丢弃并请求停止，这里只选择结束原因。
        for terminal in ("esc", "q", "d", "s", "c"):
            if terminal in commands:
                self.handle_operator_command(terminal)
                return
        for event in commands:
            if self.handle_operator_command(event):
                break

    def execute_control_step(self, row, *, tracking=True, begin_hold=False):
        recorder = self.recording.recorder
        timing = self.timing
        episode_cancel_epoch = self.episode_cancel_epoch
        submitted_command = None
        compute_start_ns = time.monotonic_ns()
        first_target = self.target_deadline_ns is None
        initializing_anchor = self.controller.anchor is None

        candidate_deadline_ns = row.control_timestamp_ns + int(self.runtime.teleop.target_max_age_s * 1e9)
        arm_published_ns = None

        def record_failure(event: dict) -> None:
            nonlocal arm_published_ns
            arm_published_ns = event["arm_published_ns"]
            if recorder is not None:
                recorder.submission_failures.append(event)
            else:
                self.termination_details.append(event)
                logger.error("遥操作试次 %d 提交故障：%s", self.episode_index, event)

        def may_submit() -> bool:
            if (not self.runtime_state.motion.operation_current(episode_cancel_epoch)
                    or self.runtime_state.motion.stop_signal.is_set()):
                raise OperationCancelled("teleop cancelled before submission")
            now_ns = time.monotonic_ns()
            if self.record_duration_expired(now_ns):
                return False
            if (now_ns >= candidate_deadline_ns or
                    self.target_deadline_ns is not None and now_ns >= self.target_deadline_ns):
                self.request_episode_end("target_expired")
                return False
            return self.check_vr_connection()

        def send_hold():
            self.robot.send_action(
                RobotCommand(arm_hold=True), expires_ns=candidate_deadline_ns, on_failure=record_failure,
            )
            self.target_deadline_ns = candidate_deadline_ns
            if begin_hold:
                # XHand 自行保持已提交的抓握目标。首条命令之前才需按反馈保持。
                if (self.last_command is None and self.runtime.hand.enabled
                        and not self.robot.hold_hand(check_abort=self.robot.check_motion_allowed)):
                    raise FeedbackUnavailable("VR pause: XHand position hold not confirmed")
                self.vr_hold_since_ns = time.monotonic_ns()

        def append_row():
            if recorder is not None and submitted_command is not None:
                issue = recorder.append(row, submitted_command)
                if issue is not None:
                    self.request_episode_end(issue)

        with self.recording.control_tick(append_row, self.errors):
            try:
                if not tracking:
                    if may_submit():
                        send_hold()
                    return
                if initializing_anchor:
                    hand_target = self.last_command.hand_qpos if self.last_command is not None else None
                    self.controller.reset(row, hand_target=hand_target)
                result, ik_anchor, discarded_position_m = self.controller.compute_target(
                    row, control_ns=compute_start_ns, on_secondary_interrupt=self.runtime_state.motion.request_emergency_stop,
                )
                if recorder is not None:
                    recorder.check_error()
                issues = self.admit_observation(row)
                if issues:
                    self.request_episode_end("control_sources: " + "; ".join(issues))
                    return
                if not may_submit():
                    return
                rejected = result.arm_qpos is None
                reason = result.rejection_reason
                if reason != self.hold_reason:
                    logger.info("Teleop %s", f"保持/等待：{reason}" if rejected else "恢复有效目标")
                    self.hold_reason = reason
                if rejected:
                    # 等待重新锚定时，旧机械臂目标已失效。
                    command = self.last_command if self.vr_recovery_samples is None else None
                    if command is None:
                        if initializing_anchor:
                            self.controller.clear()
                        if self.vr_recovery_samples is not None:
                            send_hold()
                        return
                    expires_ns = cast(int, self.target_deadline_ns)
                else:
                    command = RobotCommand(result.arm_qpos, result.hand_qpos)
                    expires_ns = candidate_deadline_ns
                submit_start_ns = time.monotonic_ns() if timing is not None else None
                try:
                    arm_published_ns = self.robot.send_action(command, expires_ns=expires_ns, on_failure=record_failure)
                    submitted_command = command
                finally:
                    submit_end_ns = time.monotonic_ns()
                    if timing is not None:
                        record_optional_timing(
                            timing, "arm_submit",
                            timestamp_ns=submit_start_ns,
                            finished_ns=submit_end_ns,
                            control_ns=row.control_timestamp_ns,
                            arm_published_ns=arm_published_ns,
                            goal_qpos=command.arm_qpos,
                            hold=command.arm_hold,
                            accepted=submitted_command is not None,
                            rejection_reason=reason,
                            on_secondary_interrupt=self.runtime_state.motion.request_emergency_stop if submitted_command is None else None,
                        )
                self.controller.commit(
                    command, ik_anchor=ik_anchor, arm_published_ns=cast(int, arm_published_ns),
                    submit_end_ns=submit_end_ns, eef_pose=None if rejected else result.eef_pose,
                    discarded_position_m=discarded_position_m,
                )
                self.last_command = command
                self.target_deadline_ns = expires_ns
                if self.vr_recovery_samples is not None:
                    self.vr_recovery_samples = None
                    logger.info("VR 跟踪恢复，已按实测位姿重新锚定。")
                    if timing is not None:
                        timing.add("vr_resumed", timestamp_ns=submit_end_ns, vr_sequence_id=row.vr["sequence_id"])
                elif first_target:
                    logger.info("Teleop first target submitted")
                    self.audio.play("begin")
            except StartPoseRejected as exc:
                logger.warning("%s", exc)
                self.request_episode_end(str(exc))
            except IKReferenceError as exc:
                self.request_episode_end(str(exc))
            except (FeedbackUnavailable, CommandExpired, HandCommandUnconfirmed) as exc:
                self.request_episode_end(str(exc))
            except OperationCancelled as exc:
                # 先检查 SDK/worker 故障，再即时登记已入队的终止意图。
                interrupted = self.poll_blocking_commands()
                if self.pending_termination_reason is None and not interrupted:
                    self.handle_executor_stop(f"control_interrupted: {exc}")

    def admit_observation(self, row):
        issues = check_device_feedback(row, self.runtime) + check_observation(
            row, self.runtime, self.capture_needs
        )
        if row.vr is not None and int(row.vr["connection_epoch"]) != self.episode_vr_epoch:
            issues.append("vr_waiting_for_current_connection")
        return issues

    def wrist_pose_jumped(self, previous: dict, vr: dict, control_ns: int) -> bool:
        control_interval_ns = control_ns - self.wrist_control_ns
        wrist_interval_ns = int(vr["wrist_recv_ts_ns"]) - int(previous["wrist_recv_ts_ns"])
        # TCP 可成批到包，两次新腕包的控制间隔和接收间隔共用同一单步上限。
        budget_s = min(max(control_interval_ns, wrist_interval_ns), 1.5 * self.control_dt_ns) / 1e9
        displacement_m = float(np.linalg.norm(vr["wrist_pos"] - previous["wrist_pos"]))
        dot = abs(float(np.dot(vr["wrist_quat_wxyz"], previous["wrist_quat_wxyz"])))
        rotation_deg = degrees(2.0 * acos(min(dot, 1.0)))
        config = self.runtime.teleop
        if (displacement_m <= config.vr_max_wrist_speed_m_s * budget_s
                and rotation_deg <= config.vr_max_wrist_angular_speed_deg_s * budget_s):
            return False
        logger.warning(
            "VR 腕姿突变，暂停跟随，序号 %d，位移 %.1f mm，转角 %.1f°，"
            "新腕包控制间隔 %.1f ms，接收间隔 %.1f ms（限值使用 %.1f ms）",
            vr["sequence_id"], displacement_m * 1e3, rotation_deg,
            control_interval_ns / 1e6, wrist_interval_ns / 1e6, budget_s * 1e3,
        )
        if self.timing is not None:
            self.timing.add(
                "vr_pose_jump", timestamp_ns=control_ns, vr_sequence_id=vr["sequence_id"],
                displacement_m=displacement_m, rotation_deg=rotation_deg, budget_s=budget_s,
                control_interval_ns=control_interval_ns, wrist_recv_interval_ns=wrist_interval_ns,
            )
        return True

    def accept_vr_observation(self, row: Observation) -> bool:
        vr = cast(dict, row.vr)
        control_ns = row.control_timestamp_ns
        previous = self.previous_vr
        if previous is None:
            self.previous_vr = vr
            self.wrist_control_ns = self.hand_pose_since_ns = control_ns
            return False
        if vr["sequence_id"] == previous["sequence_id"]:
            if self.vr_recovery_samples is not None:
                self.vr_recovery_samples = 0
            return False

        new_wrist = vr["wrist_sequence_id"] != previous["wrist_sequence_id"]
        quaternion = vr["wrist_quat_wxyz"]
        previous_quaternion = previous["wrist_quat_wxyz"]
        same_wrist = np.array_equal(vr["wrist_pos"], previous["wrist_pos"]) and (
            np.array_equal(quaternion, previous_quaternion) or np.array_equal(quaternion, -previous_quaternion)
        )
        jumped = new_wrist and not same_wrist and self.wrist_pose_jumped(previous, vr, control_ns)
        self.previous_vr = vr
        if new_wrist:
            self.wrist_control_ns = control_ns
        if jumped:
            if self.vr_recovery_samples is None:
                self.controller.clear()
                if self.recording.recorder is not None:
                    self.recording.recorder.mark_gap()
            self.vr_recovery_samples = 0
            self.hand_pose_since_ns = control_ns
            return False

        same_hand = same_wrist and (
            not self.runtime.hand.enabled or np.array_equal(vr["landmarks"], previous["landmarks"])
        )
        if self.vr_recovery_samples is not None:
            stopped = np.max(np.abs(row.arm["qvel"][0])) <= self.runtime.arm.standstill_velocity_tolerance_rad_s
            fresh_after_hold = int(vr["recv_ts_ns"]) > self.vr_hold_since_ns and joints_sampled_since(
                row, self.vr_hold_since_ns, hand_enabled=self.runtime.hand.enabled,
            )
            if not new_wrist or same_hand or not stopped or not fresh_after_hold:
                self.vr_recovery_samples = 0
                return False
            self.vr_recovery_samples += 1
            self.hand_pose_since_ns = control_ns
            return self.vr_recovery_samples >= VR_RECOVERY_SAMPLES

        if self.runtime.hand.enabled:
            if not same_hand:
                self.hand_pose_since_ns = control_ns
            elif (self.hand_pose_since_ns is not None
                  and control_ns - self.hand_pose_since_ns >= self.runtime.teleop.vr_stale_threshold_s * 1e9):
                duration_ns = control_ns - self.hand_pose_since_ns
                self.hand_pose_since_ns = None
                logger.warning(
                    "VR 新观测的腕姿与 21 个关键点已 %.2f s 完全相同，疑似追踪冻结，序号 %d",
                    duration_ns / 1e9, vr["sequence_id"],
                )
                if self.timing is not None:
                    self.timing.add(
                        "vr_pose_repeated", timestamp_ns=control_ns, vr_sequence_id=vr["sequence_id"],
                        duration_ns=duration_ns,
                    )

        return self.target_deadline_ns is not None or new_wrist

    def handle_executor_stop(self, unknown_reason="executor_stopped_unknown"):
        self.robot.check_health()
        self.request_episode_end(self.robot.arm.stop_reason or unknown_reason)

    def record_duration_expired(self, now_ns: int) -> bool:
        if self.episode_deadline_ns is None or now_ns < self.episode_deadline_ns:
            return False
        self.request_episode_end("max_record_duration", run_end_reason=RunEndReason.DURATION_COMPLETE)
        return True

    def run_control_tick(self):
        recorder = self.recording.recorder
        if self.pending_termination_reason is not None:
            return
        if not self.check_vr_connection():
            return
        now_ns = time.monotonic_ns()
        if self.record_duration_expired(now_ns) or self.runtime_state.motion.stop_signal.is_set():
            return
        if self.next_tick_ns is not None and now_ns < self.next_tick_ns:
            return
        planned_ns = now_ns if self.next_tick_ns is None else self.next_tick_ns
        self.next_tick_ns = next_tick_ns(planned_ns, self.control_dt_ns, now_ns)
        timing = self.timing
        missed_slots = (self.next_tick_ns - planned_ns) // self.control_dt_ns - 1
        if self.vr_recovery_samples is not None and (missed_slots > 0 or self.robot.hand_feedback_pending):
            self.vr_recovery_samples = 0
        if missed_slots > 0:
            if recorder is not None:
                recorder.mark_gap()
            if timing is not None:
                timing.add("control_miss", timestamp_ns=now_ns, scheduled_ns=planned_ns, slots=missed_slots)
        if self.target_deadline_ns is not None and now_ns >= self.target_deadline_ns:
            if timing is not None:
                timing.add("control_skip", timestamp_ns=now_ns, scheduled_ns=planned_ns, reason="target_expired")
            self.request_episode_end("target_expired")
            return
        if self.robot.hand_feedback_pending:
            if timing is not None:
                timing.add("control_skip", timestamp_ns=now_ns, scheduled_ns=planned_ns, reason="hand_feedback_pending")
            if recorder is not None:
                recorder.mark_gap()
            return
        row = read_observation(self.sensors.channels, self.robot, needs=self.capture_needs)
        issues = self.admit_observation(row)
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
        paused = self.vr_recovery_samples is not None
        if paused and issues in (["vr_stale"], ["vr_unavailable"]):
            self.vr_recovery_samples = 0
        elif issues:
            self.request_episode_end("control_sources: " + "; ".join(issues))
            return
        if not issues and self.accept_vr_observation(row):
            self.execute_control_step(row)
        elif self.vr_recovery_samples is not None:
            self.execute_control_step(row, tracking=False, begin_hold=not paused)
        elif self.target_deadline_ns is not None and self.pending_termination_reason is None:
            if recorder is not None:
                recorder.mark_gap()
            if timing is not None:
                timing.add("control_skip", timestamp_ns=now_ns, scheduled_ns=planned_ns, reason="vr_no_new_observation")

    def service_episode(self, timeout):
        if not self.runtime_state.motion.estop_request and not self.check_vr_connection():
            return False
        try:
            if self.runtime_state.motion.stop_signal.is_set():
                self.robot.service_idle()
            else:
                self.robot.service_feedback()
        except FeedbackUnavailable as exc:
            self.request_episode_end(str(exc))
        if self.runtime_state.motion.estop_request:
            self.request_episode_end(
                "estop", run_end_reason=RunEndReason.ESTOP,
            )
        if self.pending_termination_reason is not None:
            return False
        if self.recording.recorder is not None:
            self.recording.recorder.check_error()
        if self.next_tick_ns is not None:
            timeout = min(timeout, max(0.0, (self.next_tick_ns - time.monotonic_ns()) / 1e9))
        events, stopped = self.keyboard.poll(timeout=timeout)
        self.handle_commands(events)
        if self.pending_termination_reason is None:
            if self.runtime_state.motion.cancel_epoch != self.episode_cancel_epoch:
                self.request_episode_end("operator_cancelled")
            elif stopped:
                self.handle_executor_stop()

        return (
            self.pending_termination_reason is None
            and not self.runtime_state.motion.quit_requested
        )

    def run_episode(self, expected_cancel_epoch):
        """顺序准备、控制、停止与录制收尾；每次 B 都创建独立新段。"""
        primary_failure = None
        try:
            if not self.start_episode(expected_cancel_epoch):
                return
            while self.service_episode(0.005):
                self.run_control_tick()
        except BaseException as exc:
            primary_failure = exc
            # 主错误由会话边界报告；阻塞停止前仍须锁存中断并标记本段失败。
            if isinstance(exc, KeyboardInterrupt):
                self.runtime_state.motion.request_emergency_stop()
            self.request_episode_end("episode_failed", run_end_reason=RunEndReason.FAILED)
            raise
        finally:
            if self.episode_cancel_epoch is not None:
                if self.pending_termination_reason is None:
                    self.request_episode_end(
                        "interrupted",
                        run_end_reason=(
                            RunEndReason.QUIT if self.runtime_state.motion.quit_requested
                            else RunEndReason.CANCELLED
                        ),
                    )
                self.end_episode(primary_failure)

    def run(self):
        while not self.runtime_state.motion.quit_requested:
            self.robot.service_idle()
            if self.runtime_state.motion.estop_request:
                break
            self.keyboard.allow_start()
            self.handle_commands(self.keyboard.poll(timeout=0.005)[0])
