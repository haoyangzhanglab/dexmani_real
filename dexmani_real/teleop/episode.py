"""遥操作控制循环与单段示教录制。"""

import logging
import time
from dataclasses import dataclass
from typing import cast

from dexmani_real.control.ik import IKReferenceError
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
    check_observation,
    initial_joint_issue,
    read_observation,
)
from dexmani_real.runtime.session import EndReason, Episode
from dexmani_real.teleop.controller import StartPoseRejected
from dexmani_real.teleop.tracking import VR_RECOVERY_SAMPLES, VRMotionTracker, VRUpdate
from dexmani_real.utils.timing import next_tick_ns, record_optional_timing

logger = logging.getLogger(__name__)
TICK_REJECTIONS = (StartPoseRejected, IKReferenceError, FeedbackUnavailable, CommandExpired, HandCommandUnconfirmed)


@dataclass
class TrackingPause:
    """保持确认后，才开始累计连续、稳定的新腕部样本。"""

    confirmed_ns: int | None = None
    stable_samples: int = 0

    def ready(self, row: Observation, motion: VRUpdate | None, runtime) -> bool:
        # 保持确认后，VR 必须更新，关节反馈允许与确认同刻。
        since = self.confirmed_ns
        stable = (
            since is not None
            and motion is not None
            and motion.new_wrist
            and not motion.pose_repeated
            and int(cast(dict, row.vr)["recv_ts_ns"]) > since
            and runtime.arm.within_standstill_speed(row.arm["qvel"][0])
            and row.sampled_since(since, hand_enabled=runtime.hand.enabled)
        )
        self.stable_samples = self.stable_samples + 1 if stable else 0
        return self.stable_samples >= VR_RECOVERY_SAMPLES


class TeleopEpisode(Episode):
    """一次 B 开始的示教。腕部基准、暂停计数与目标期限均不跨轮。"""

    collection_source = "teleop"
    duration_detail = "max_record_duration"

    def __init__(self, session, epoch: int):
        super().__init__(session, epoch)
        self.channels = session.sensors.channels
        self.timing = session.timing
        self.vr_epoch = self.channels.vr_connection_epoch.value
        self.needs = VR_RECORDING_NEEDS if session.recording_dir is not None else VR_NEEDS
        self.tracking = VRMotionTracker(
            self.controller.config,
            control_dt_ns=self.controller.period_ns,
            hand_enabled=self.runtime.hand.enabled,
            timing=self.timing,
        )
        self.pause: TrackingPause | None = None
        self.last_command: RobotCommand | None = None
        self.target_deadline_ns: int | None = None
        self.hold_reason: str | None = None
        self.details: list[dict] = []

    def run_control(self):
        """按控制频率采样，拍间继续处理停止和手部反馈中断。"""
        logger.info("Teleop preparing")
        self.prepare()
        motion = self.motion
        next_control_ns = None
        while not self.finished:
            self.poll_control(next_control_ns)
            now_ns = time.monotonic_ns()
            if self.finished or self.duration_expired(now_ns) or motion.stop_signal.is_set():
                continue
            planned_ns = now_ns if next_control_ns is None else next_control_ns
            if now_ns >= planned_ns:
                next_control_ns = next_tick_ns(planned_ns, self.controller.period_ns, now_ns)
            try:
                self.run_control_tick(now_ns, planned_ns)
            except TICK_REJECTIONS as exc:
                self.stop(str(exc))
            except OperationCancelled as exc:
                # 先传播设备故障，再处理已入队的停止意图。
                self.robot.check_health()
                if not self.session.poll_operator() and motion.accepts_operations:
                    self.stop(self.robot.arm.stop_reason or f"control_interrupted: {exc}")

    def prepare(self) -> None:
        try:
            if self.preparation_interrupted():
                return

            self.robot.stop()
            # 各来源先于 writer 就绪；等待与资源初始化期间设备保持停止。
            if self.wait_for_observation() is None:
                return
            started = self.begin_control(
                self.session.task_name,
                control_hz=self.runtime.teleop.control_hz,
                poll_operator=self.preparation_interrupted,
            )
            if started is not None:
                logger.info("Teleop active")
            elif not self.finished and not self.preparation_interrupted():
                self.stop("begin_unavailable")
        except OperationCancelled as exc:
            if self.preparation_interrupted():
                return
            if not isinstance(exc, FeedbackUnavailable):
                raise
            self.stop(str(exc))

    def run_control_tick(self, now_ns: int, planned_ns: int):
        """到拍时采样。腕姿跳变立即制动，恢复须等连续新帧，重复帧不延长旧目标。"""
        if (sample := self._tracking_observation(now_ns, planned_ns)) is None:
            return
        row, motion = sample
        if motion is not None and motion.jumped:
            first_jump = self.pause is None
            self.pause_tracking(hand_feedback_lost=False)
            self.send_hold(self.command_deadline(row.control_timestamp_ns), brake=first_jump)
            return
        if self.pause is not None:
            if not self.pause.ready(row, motion, self.runtime):
                self.send_hold(self.command_deadline(row.control_timestamp_ns))
                return
        elif motion is None or (self.target_deadline_ns is None and not motion.new_wrist):
            if self.target_deadline_ns is not None:
                if self.recorder is not None:
                    self.recorder.mark_gap()
                self.record_skip(now_ns, planned_ns, "vr_no_new_observation")
            return
        self.track(row)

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

        command = target.command
        if target.reason != self.hold_reason:
            logger.info("Teleop %s", f"保持/等待：{target.reason}" if command is None else "恢复有效目标")
            self.hold_reason = target.reason
        previous_deadline = self.target_deadline_ns
        # 仅普通跟踪拒解时可重新提交旧目标，仍然沿用原租期。
        if command is None and self.pause is None and previous_deadline is not None:
            command, deadline = self.last_command, previous_deadline
        if command is None:
            self.controller.clear()
            if previous_deadline is not None:
                self.send_hold(deadline)
            return
        submission = self.submit(command, deadline)
        # 先保存提交事实。更新映射或语音提示失败也不会漏掉已提交的目标。
        if not self.record_frame(row, submission):
            return
        self.controller.commit(submission, target)
        self.last_command = submission.command
        if self.pause is not None:
            self.pause = None
            logger.info("VR 跟踪恢复，已按实测位姿重新锚定。")
            if self.timing is not None:
                self.timing.add("vr_resumed", vr_sequence_id=cast(dict, row.vr)["sequence_id"])
        elif previous_deadline is None:
            logger.info("Teleop first target submitted")
            self.session.audio.play("begin")

    def submit(self, command: RobotCommand, deadline_ns: int):
        # 等待邮箱、SDK 写入和回执也占用旧目标的剩余时间。新目标单独计时。
        previous = self.target_deadline_ns
        submission = self.robot.send_action(
            command,
            expires_ns=min(previous, deadline_ns) if previous is not None else deadline_ns,
            arm_expires_ns=deadline_ns,
            on_failure=self.record_submission_failure,
        )
        self.target_deadline_ns = deadline_ns
        return submission

    def send_hold(self, deadline_ns: int | None, *, brake: bool = False):
        if deadline_ns is None:
            return
        # 首次腕姿跳变立即制动。仅手部反馈中断时，不为尚未跟随的臂发布目标。
        hand_deadline_ns = self.target_deadline_ns
        if brake or hand_deadline_ns is not None:
            # 臂已发布新目标，配对的手部保持仍须在本次提交的原期限内确认。
            hand_deadline_ns = self.submit(RobotCommand(arm_hold=True), deadline_ns).expires_ns
        # 机械臂持续续租；手部只在没有可沿用的指令时确认一次位置保持。
        assert self.pause is not None
        if self.pause.confirmed_ns is not None:
            return
        if self.runtime.hand.enabled and self.last_command is None:
            if self.robot.hand_feedback_pending:
                return
            if not self.robot.hold_hand(deadline_ns=hand_deadline_ns, check_abort=self.robot.check_motion_allowed):
                raise FeedbackUnavailable("XHand position hold not confirmed")
        self.pause.confirmed_ns = time.monotonic_ns()

    def command_deadline(self, control_ns: int) -> int | None:
        """跟踪和保持在提交前都要检查取消、连接和新旧目标的时限。"""
        motion = self.motion
        if not motion.operation_current(self.epoch) or motion.stop_signal.is_set():
            raise OperationCancelled("teleop cancelled before submission")
        now = time.monotonic_ns()
        if self.duration_expired(now) or not self.check_vr_connection():
            return None
        deadline = control_ns + int(self.runtime.teleop.target_max_age_s * 1e9)
        if now >= deadline or (self.target_deadline_ns is not None and now >= self.target_deadline_ns):
            self.stop("target_expired")
            return None
        return deadline

    def _tracking_observation(self, now_ns: int, planned_ns: int) -> tuple[Observation, VRUpdate | None] | None:
        """拍间只处理新的手部中断。到拍后即使 VR 未更新，仍可用本拍观测处理保持。"""
        pending = self.robot.hand_feedback_pending
        waiting = self.pause is not None and self.pause.confirmed_ns is None
        if now_ns < planned_ns and (not pending or waiting):
            return None
        if now_ns >= planned_ns + self.controller.period_ns:
            self._missed_tick(now_ns, planned_ns, pending)
        if self.target_deadline_ns is not None and now_ns >= self.target_deadline_ns:
            self.record_skip(now_ns, planned_ns, "target_expired")
            self.stop("target_expired")
            return None
        if pending:
            if not waiting:
                self.pause_tracking(hand_feedback_lost=True)
            self.record_skip(now_ns, planned_ns, "hand_feedback_pending")
            if self.target_deadline_ns is not None:
                self.send_hold(self.command_deadline(now_ns))
            return None

        row = read_observation(self.channels, self.robot, needs=self.needs)
        issues = self.observation_issues(row)
        if self.timing is not None:
            self.timing.record_vr_tick(row, planned_ns, issues)
        # 读取快照期间可能已断线，更新腕部基准前复核连接。
        if not self.check_vr_connection():
            return None
        if issues and (self.pause is None or issues not in (["vr_stale"], ["vr_unavailable"])):
            self.stop("control_sources: " + "; ".join(issues))
            return None
        if waiting or issues:
            return row, None
        return row, self.tracking.update(row, active=self.pause is None)

    def pause_tracking(self, *, hand_feedback_lost: bool):
        if self.pause is None:
            self.controller.clear()
            if self.recorder is not None:
                self.recorder.mark_gap()
            self.pause = TrackingPause()
        self.pause.stable_samples = 0
        if hand_feedback_lost:
            # 腕姿跳变仍可沿用已提交的手部目标，反馈中断则须重新确认实测位置保持。
            self.last_command = None
            self.tracking.reset()
            self.pause.confirmed_ns = None

    def observation_issues(self, row: Observation) -> list[str]:
        now = time.monotonic_ns()
        issues = row.feedback_issues(self.runtime.arm, self.runtime.hand, now_ns=now)
        issues.extend(check_observation(row, self.runtime, self.needs, now_ns=now))
        if row.vr is not None and row.vr["connection_epoch"] != self.vr_epoch:
            issues.append("vr_waiting_for_current_connection")
        return issues

    def check_vr_connection(self) -> bool:
        if self.channels.vr_connection_epoch.value == self.vr_epoch:
            return True
        self.stop("vr_disconnected")
        return False

    def preparation_interrupted(self) -> bool:
        self.robot.check_health()
        self.session.poll_operator()
        if not self.finished and not self.motion.operation_current(self.epoch):
            self.stop("preparation_cancelled")
        return self.finished or not self.check_vr_connection()

    def initial_observation(self, after_ns, *, include_payloads):
        if self.preparation_interrupted():
            return None
        row = read_observation(self.channels, self.robot, needs=self.needs, include_visual_payloads=include_payloads)
        self.robot.service_feedback(row)
        issues = self.observation_issues(row)
        issue = (
            "initial_observation_unavailable: " + "; ".join(issues)
            if issues
            else initial_joint_issue(row, self.robot, after_ns)
        )
        return None if self.preparation_interrupted() else (row, issue)

    def poll_control(self, next_control_ns: int | None):
        """等待下一拍前先服务设备。按键等待期间也可能发生取消或 VR 重连。"""
        motion = self.motion
        if not motion.estop_request and not self.check_vr_connection():
            return
        try:
            self.robot.service_feedback()
        except FeedbackUnavailable as exc:
            self.stop(str(exc))
            return
        if motion.estop_request:
            self.stop("estop", reason="estop")
        if self.finished:
            return
        if self.recorder is not None:
            self.recorder.check_error()

        timeout = 0.0 if motion.stop_signal.is_set() else 0.005
        if next_control_ns is not None:
            timeout = min(timeout, max(0.0, (next_control_ns - time.monotonic_ns()) / 1e9))
        events, stopped = self.session.keyboard.poll(timeout=timeout)
        self.session.poll_operator(events)
        if self.finished:
            return
        if motion.cancel_epoch != self.epoch:
            self.stop("operator_cancelled")
        elif stopped:
            self.robot.check_health()
            self.stop(self.robot.arm.stop_reason or "executor_stopped_unknown")
        elif motion.quit_requested:
            self.stop("interrupted", reason="quit")
        else:
            self.check_vr_connection()

    def _missed_tick(self, now_ns: int, planned_ns: int, pending: bool):
        if self.pause is not None:
            self.pause.stable_samples = 0
        elif self.recorder is not None and not pending:
            self.recorder.mark_gap()
        if self.timing is not None:
            missed = (now_ns - planned_ns) // self.controller.period_ns
            self.timing.add("control_miss", timestamp_ns=now_ns, scheduled_ns=planned_ns, slots=missed)

    def record_skip(self, now_ns: int, planned_ns: int, reason: str):
        if self.timing is not None:
            self.timing.add("control_skip", timestamp_ns=now_ns, scheduled_ns=planned_ns, reason=reason)

    def record_submission_failure(self, event: dict) -> None:
        recorder = self.recorder
        if recorder is not None:
            recorder.submission_failures.append(event)
        else:
            self.details.append(event)
            logger.error("遥操作试次 %d 提交故障：%s", self.session.episode_index, event)

    def stop(self, detail: str, *, reason: EndReason = "cancelled"):
        """立即停止。已有的结束原因仅在后续发生错误时升级为失败。"""
        self.motion.stop_signal.set()
        if self.finished and (reason != "failed" or self.reason == "failed"):
            return
        self.reason = reason
        self.details.append({"stage": "termination", "reason": detail})
        if self.timing is not None:
            record_optional_timing(
                self.timing,
                "episode_end",
                outcome=reason,
                reason=detail,
                on_secondary_interrupt=self.motion.request_emergency_stop if reason == "failed" else None,
            )
        logger.info("请求结束本段：%s（%s）。", reason, detail)
