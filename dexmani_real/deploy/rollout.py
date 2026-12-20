"""单轮策略运行。观测历史和预测窗口仅在该轮有效。"""

import logging
import time
from collections import deque
from typing import Literal, cast

from dexmani_real.control.ik import IKReference, IKReferenceError
from dexmani_real.deploy.actions import ActionRejected, correct_model_step, decode_action
from dexmani_real.deploy.dagger import VRIntervention, VRPause
from dexmani_real.deploy.results import RolloutResult, utc_now
from dexmani_real.deploy.scheduler import ActionScheduler, SelectedAction, WindowEnd
from dexmani_real.deploy.trace import PolicyTrace
from dexmani_real.devices.commands import (
    ARM_HOLD,
    COMMAND_LEASE_NS,
    CommandSubmission,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    HandFeedbackGap,
    OperationCancelled,
    RobotCommand,
)
from dexmani_real.devices.state import RobotState
from dexmani_real.geometry.pose import DegenerateRotationError
from dexmani_real.geometry.robot_model import HandTargetRejected, PositionLimitError, arm_reference_from_feedback
from dexmani_real.runtime import observation as obs
from dexmani_real.runtime.episode import EndReason, Episode
from dexmani_real.storage.schema import tactile_calibration_flags
from dexmani_real.teleop.wrist import StartPoseRejected
from dexmani_real.utils.log import error_detail
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S

logger = logging.getLogger(__name__)

ARM_HOLD_REFRESH_S = 1.0
ControlPhase = Literal[
    "RUNNING", "RESUMING", "TAKEOVER_PENDING", "EXPERT", "EXPERT_PAUSED", "RETURN_PENDING", "RETURNING"
]
HUMAN_PHASES = ("TAKEOVER_PENDING", "EXPERT", "EXPERT_PAUSED")
RETURN_PHASES = ("RETURN_PENDING", "RETURNING")


class PolicyRollout(Episode):
    observation_timeout_reason = "failed"

    def __init__(self, session, *, index: int, epoch: int):
        super().__init__(session, epoch)
        self.channels = session.sensors.channels if session.sensors is not None else None
        self.model, self.inputs = session.model, session.inputs
        self.result = RolloutResult(index)
        info = self.inputs.info
        self.scheduler = ActionScheduler(
            self.runtime.execution,
            info.future_steps,
            targets=self.targets,
            submission_budget_ns=self.runtime.hand.submission_budget_ns,
        )
        # 设备快照有独立的只读载荷，历史窗口只持有引用，组帧交给模型线程。
        self.history: deque[obs.Observation] = deque(maxlen=info.n_obs_steps)
        self.trace = PolicyTrace(session.output_dir if session.trace_enabled else None, index)
        self.intervention = None
        if self.teleoperator is not None:
            self.intervention = VRIntervention(self.robot, self.teleoperator, self.channels)
        self.collection_source = self.inputs.recording_source or "policy_rollout"
        self.ik_reference: IKReference | None = None
        self.phase: ControlPhase = "RUNNING"
        self.next_arm_hold_ns: int  # 首次保持发布后，按实际发布时间续租。
        self.hand_hold_ns: int | None = None
        self.tactile_wait_until_ns: int | None = None

    def run_control(self):
        try:
            self.prepare()
            while not self.finished:
                timeout = min(0.005, max(0, self.scheduler.next_step_ns - time.monotonic_ns()) / 1e9)
                if self._service_control(timeout):
                    self.run_control_tick()
        except OperationCancelled as exc:
            # 取消不能掩盖同时发生的设备或 worker 故障。
            self.robot.check_health()
            self.session.poll_operator()
            preparing = self.scheduler.started_ns is None
            if preparing and self.motion.operation_current(self.epoch) and not isinstance(exc, FeedbackUnavailable):
                raise
            self.stop(str(exc))

    def _service_control(self, timeout: float) -> bool:
        """控制拍之间和拍内等待共用同一组停止条件。"""
        self.session.poll_operator(timeout=timeout)
        self.robot.service_feedback()
        if self.finished:
            return False
        self.check_motion()
        self.check_recording()
        return not self.duration_expired()

    def prepare(self):
        session, inputs = self.session, self.inputs
        self._poll_preparation()
        self.robot.stop(mode="standby")
        self.motion.require_hand_ready()
        # 待命时可重新校零，每轮按当前状态记录，两个触觉通道共用一次校准。
        if inputs.tactile_channels:
            flags = tactile_calibration_flags(self.robot.hand.tactile_calibration_metadata)
            self.result.tactile_calibration = flags
            for name in inputs.features.tactile_fields:
                expected = (inputs.info.data_processing or {}).get(name, {})
                if not flags.items() <= expected.items():
                    logger.warning("请核对触觉校准条件，训练数据=%s，本轮=%s", expected or "未知", flags)
                    break
        if inputs.hoi:
            assert self.channels is not None
            self.channels.request_hoi(active=True)
        timeout_s = 120.0 if inputs.hoi else INITIAL_STATE_TIMEOUT_S
        row = self.wait_for_observation(timeout_s=timeout_s, include_payloads=not self.model.warmed_up)
        if row is None:
            return
        self.model.prepare_episode(
            inputs, row, service=lambda: self._poll_preparation("policy preparation cancelled", service_feedback=True)
        )
        if inputs.recording_source:
            self._poll_preparation("cancelled before recorder start")
        started_ns = self.begin_control(
            inputs.info.task_name,
            control_hz=self.runtime.execution.control_hz,
            poll_operator=session.poll_operator,
            index=self.result.index,
        )
        if started_ns is None:
            if self.finished:
                return
            raise OperationCancelled("final admission declined")
        self.scheduler.started_ns = started_ns
        self.result.started_utc = utc_now()
        logger.info("第 %03d 轮开始，等待首个预测。", self.result.index)

    def run_control_tick(self) -> None:
        """在同一个时钟上执行人工示范或策略。只有完整提交才能更新控制参考。"""
        self.collect_model_task()
        if self.finished or self._expert_expired():
            return
        holding = self.phase not in ("RUNNING", "EXPERT")
        if holding:
            if self.targets.expired(time.monotonic_ns()):
                self.stop("target_expired")
                return
            self.refresh_hold()
        skipped = self.scheduler.advance(time.monotonic_ns())
        if skipped:
            self.history.clear()
            self.mark_gap()
        try:
            if self.phase in HUMAN_PHASES:
                assert self.intervention is not None
                # 等待制动取走时仍要检查腕姿，能否重新锚定由 VRRecovery 判断。
                if skipped:
                    self.intervention.recovery.window.reset()
                self._expert_tick(self.intervention, due=skipped is not None)
            elif not (holding and skipped is not None and self.robot.arm_hold_pending):
                self._policy_tick(skipped)
        except (StartPoseRejected, IKReferenceError, HandTargetRejected) as exc:
            self.stop(str(exc))

    def _policy_tick(self, skipped: int | None) -> None:
        """每拍只读一次。等待时只检查来源，DAgger 在人工控制时另行录制。"""
        if skipped is None:
            if not self._pause_if_interrupted() and self.phase in RETURN_PHASES:
                self._observe_return(deadline_ns=self.control_deadline(self.scheduler.next_step_ns))
            return
        if skipped * self.scheduler.dt_ns >= self.scheduler.max_age_ns and (
            self.scheduler.active or (self.phase == "RUNNING" and self.targets.last is not None)
        ):
            self._finish_expired_window("prediction_expired")
            return
        request = self.model.request
        ready = (self.phase == "RUNNING" or self.hand_hold_ns is not None) and (
            request is None or request is self.scheduler.pending
        )
        sample = self.inputs.read(
            self.channels,
            self.robot,
            "control" if ready else "metadata",
            deadline_ns=self.control_deadline(self.scheduler.next_step_ns, reserve_hand=ready),
        )
        if sample.recording_issue:
            self._truncate_recording(sample.recording_issue)
            return
        row = sample.model
        if not self._model_input_valid(row) or not ready:
            return
        if self.phase in RETURN_PHASES and self._observe_return(row) is None:
            return
        submission = step = None
        try:
            if (selected := self._select_action(row)) is not None:
                command, step = decode_action(
                    selected.action,
                    self.robot,
                    solver=self.session.solver,
                    measured=row.arm["qpos"][0],
                    reference=self.ik_reference,
                )
                submission = self._submit_policy(row, command, selected)
        except (DegenerateRotationError, ActionRejected) as exc:
            self.stop(f"action_rejected: {exc}")
            return
        except (PositionLimitError, HandCommandUnconfirmed) as exc:
            self.stop(str(exc))
            return

        # 断段后首条完整提交前的空拍由录制器过滤。停止信号不能抹掉已提交动作。
        if submission is None and self.motion.stop_signal.is_set():
            return
        if sample.raw is not None and not self.record_frame(sample.raw, submission):
            return
        if self.duration_expired():
            return
        if submission is None:
            # 末槽没能提交时，趁上一目标仍有效请求保持，不能等到下一拍才发现租期已过。
            if self.phase == "RUNNING" and self.targets.expired(self.scheduler.next_step_ns):
                self._finish_expired_window("prediction_expired")
            return
        if step is not None:
            self.ik_reference = step.commit(submission)

    def _select_action(self, row) -> SelectedAction | None:
        """接纳观测，选取本拍动作并按需预取下一段预测。"""
        self.history.append(row)
        self.check_motion()
        if self.duration_expired():
            return None
        scheduler = self.scheduler
        source_ns = self.inputs.source_time(row)
        decision = scheduler.select(time.monotonic_ns(), source_ns=source_ns)
        if request := decision.request:
            self.model.predict(self.inputs, self.history, request)
            self.trace.requested(request, row)
        # 拍内等待可能转交控制权。只接纳仍属当前请求的结果。
        pending = scheduler.pending
        if (
            scheduler.mode == "sync"
            and decision.window_end is None
            and pending is not None
            and self.collect_model_task(self._service_sync_wait)
            and scheduler.plan is not None
            and scheduler.plan.request is pending
        ):
            decision = scheduler.select_ready(time.monotonic_ns())
        if decision.window_end is not None:
            self._finish_expired_window(decision.window_end)
            return None
        selected = decision.selected
        if selected is None:
            return None
        if self.deadline_ns is not None and self.deadline_ns < selected.submit_by_ns:
            selected = selected._replace(submit_by_ns=self.deadline_ns)
        # 本拍已无联合提交余量时跳过解码和 IK。
        if not self.robot.hand_submission_fits(selected.submit_by_ns):
            return None
        return selected

    def _service_policy_wait(self, *, timeout: float = 0) -> bool:
        """拍内等待时仍处理停止、接管和设备异常，控制权变化即放弃原动作。"""
        return self._service_control(timeout) and self.scheduler.active and not self._pause_if_interrupted()

    def _service_sync_wait(self) -> bool:
        if not self._service_policy_wait():
            return False
        pending = self.scheduler.pending
        assert pending is not None
        deadline = self.control_deadline(min(pending.first_by_ns, self.scheduler.next_step_ns))
        return self.robot.hand_submission_fits(deadline)

    def _submit_policy(self, row, command: RobotCommand, selected: SelectedAction) -> CommandSubmission | None:
        """交还时在 IK 后再读一次停稳反馈。所有阻塞计算结束后复核本拍来源和时限。"""
        submit_by = selected.submit_by_ns
        latest = submit_by - self.scheduler.submission_budget_ns
        # 推理延迟可能压缩下一步的实际间隔。只等待本拍内可满足的最短时间，禁止追发。
        due = self.robot.earliest_submission_ns(command)
        while (now := time.monotonic_ns()) < due < latest:
            if not self._service_policy_wait(timeout=min(0.005, (due - now) / 1e9)):
                return None
        initial = None
        if self.phase == "RETURNING" and (initial := self._observe_return(deadline_ns=latest)) is None:
            return None
        if self._control_changed():
            return None
        self.check_motion()
        if self.duration_expired() or not self._model_input_valid(row, before_submission=True):
            return None
        now = time.monotonic_ns()
        if end := self.scheduler.window_end(now):
            self._finish_expired_window(end)
            return None
        if max(now, due) >= latest:
            return None
        try:
            if self.targets.last is None or self.targets.last.command.hand_qpos is None:
                if initial is None:
                    initial = self.robot.read_state(deadline_ns=latest)
                initial.require_feedback(self.runtime.arm, self.runtime.hand)
                assert initial.hand is not None
                command = correct_model_step(
                    command.arm_qpos,
                    command.hand_qpos,
                    self.robot,
                    initial.arm["qpos"][0],
                    initial.hand["qpos"][0],
                    joint=self.session.solver is None,
                )
                if (
                    self._control_changed()
                    or self.duration_expired()
                    or not self._model_input_valid(row, before_submission=True)
                ):
                    return None
            submission = self.submit_target(
                command,
                source="policy",
                stream_from=row,
                arm_expires_ns=min(now + COMMAND_LEASE_NS, selected.arm_expires_ns),
                submit_by_ns=submit_by,
                initial_state=initial,
            )
        except HandFeedbackGap:
            self._begin_hold()
            return None
        if submission is None:
            return None
        self.result.policy_submissions += 1
        self.scheduler.commit()
        self.phase = "RUNNING"
        self.trace.submitted(submission, self.scheduler.last_slot, row, selected)
        return submission

    def collect_model_task(self, service=None) -> bool:
        """仅当模型空闲且本轮仍可继续时返回 True。段间也要收回被打断的预热。"""
        if self.model.idle:
            return not self.finished
        request = self.model.request
        try:
            result = self.model.collect(service)
        except Exception as exc:
            # 接管已清空策略窗口，只可能收到旧预测。服务回调异常时任务仍在途。
            if self.finished or self.phase not in HUMAN_PHASES or not self.model.idle:
                raise
            self.errors.append(("discarded_prediction", exc))
            logger.exception("已作废的推理失败，人工纠正仍有效。本轮不能交还策略，请按 S 停止。")
            return True
        if request is not None and result is not None:
            actions, inference_ns = result
            self.scheduler.resolve(request, actions)
            self.trace.predicted(request, inference_ns, actions)
        return self.model.idle and not self.finished

    def _finish_expired_window(self, end: WindowEnd) -> None:
        self.collect_model_task()
        if self.finished:
            return
        now = time.monotonic_ns()
        if self.targets.expired(now):
            self.stop("target_expired")
            return
        if end == "handoff_missed" and self.scheduler.adopt_at_time(now):
            return
        self._begin_hold()

    def _pause_if_interrupted(self, *, check_tracking: bool = True) -> bool:
        """首条预测也不能跨过反馈中断。提交前和拍间还要复查最新的物体跟踪。"""
        since = self.scheduler.started_ns if self.targets.last is None else self.hand_hold_ns
        if self.hand_interrupted(since) or (check_tracking and self.inputs.tracking_unavailable(self.channels)):
            self._begin_hold()
            return True
        return False

    def refresh_hold(self, *, start=False):
        previous = self.hand_hold_ns
        hand_deadline_ns = self.targets.expires_ns
        if start or (time.monotonic_ns() >= self.next_arm_hold_ns and not self.robot.arm_hold_pending):
            self.check_motion()
            state = self.robot.read_state(deadline_ns=hand_deadline_ns)
            now = time.monotonic_ns()
            if not state.arm_fresh(self.runtime.arm, now):
                raise FeedbackUnavailable("device feedback: arm_feedback_stale")
            submission = self.submit_target(ARM_HOLD, arm_expires_ns=now + COMMAND_LEASE_NS)
            assert submission is not None
            hand_deadline_ns = submission.submit_by_ns
            self.next_arm_hold_ns = cast(int, submission.arm_published_ns) + int(ARM_HOLD_REFRESH_S * 1e9)
        if start:
            self.hand_hold_ns = None
        elif previous is not None and self.hand_interrupted(previous):
            # 同一次轮询就可能重新确认保持，旧预测不能跨过反馈中断。
            self._clear_policy_context()
            self.hand_hold_ns = None
        if self.hand_hold_ns is None:
            self.hand_hold_ns = self.robot.hold_hand(deadline_ns=hand_deadline_ns, check_abort=self.check_motion)

        if self.intervention is not None and (start or previous != self.hand_hold_ns):
            self.intervention.recovery.reset(self.hand_hold_ns)

    def _clear_policy_context(self) -> None:
        self.history.clear()
        self.scheduler.clear()
        self.ik_reference = None

    def _begin_hold(
        self, phase: Literal["RESUMING", "TAKEOVER_PENDING", "EXPERT_PAUSED", "RETURN_PENDING"] = "RESUMING"
    ) -> None:
        """离开实际控制时才断段、发布保持。再次中断只丢弃尚未执行的预测。"""
        previous = self.phase
        # 交还期间失去反馈要重新累计停稳，其余策略中断等待新观测。
        if phase == "RESUMING" and previous in RETURN_PHASES:
            phase = "RETURN_PENDING"
        # 跳拍可能先清掉历史，在途的预测仍须按控制权作废。
        self._clear_policy_context()
        self.phase = phase
        if previous in ("RUNNING", "EXPERT"):
            self.mark_gap()
            self.refresh_hold(start=True)
        elif self.intervention is not None and phase != "RESUMING" and phase != previous:
            self.intervention.recovery.reset(self.hand_hold_ns)
        if phase == "EXPERT_PAUSED":
            logger.warning("人工跟随已暂停。保持手形稳定后按 V 重新接管，按 S 结束本轮。")

    def clutch(self) -> None:
        """人工移手期间继续保持，不交还策略或复用已有预测。"""
        if self.phase in ("EXPERT", "TAKEOVER_PENDING") and not self.finished and not self._expert_expired():
            self._begin_hold("EXPERT_PAUSED")

    def toggle_intervention(self) -> None:
        if self.intervention is None or self.finished or self.scheduler.started_ns is None:
            return
        if self.motion.stop_signal.is_set() or self.duration_expired():
            return
        if self.phase not in HUMAN_PHASES or self.phase == "EXPERT_PAUSED":
            self.tactile_wait_until_ns = None
            self.intervention.begin()
            self._begin_hold("TAKEOVER_PENDING")
        elif not self._expert_expired():
            if self.errors:
                self.stop("policy_unavailable", reason="failed")
                return
            self._begin_hold("RETURN_PENDING")
            logger.info("交还策略，保持至首条新预测提交。")

    def _expert_expired(self) -> bool:
        if self.phase == "EXPERT" and self.targets.expired(time.monotonic_ns()):
            self.stop("target_expired")
            return True
        return False

    def _expert_sample_valid(self, row) -> bool:
        row.require_feedback(self.runtime.arm, self.runtime.hand)
        if self.inputs.record_rgbd and (
            issue := obs.camera_issue(row.camera, self.runtime.camera, now_ns=time.monotonic_ns())
        ):
            self._truncate_recording(issue)
            return False
        return True

    def _expert_pause(self, reason: VRPause, row) -> None:
        if reason == "wait":
            return
        if reason in ("pending", "gap") and self.wait_vr(row, continuous=reason == "pending"):
            return
        if not self._expert_expired():
            self._begin_hold("TAKEOVER_PENDING" if reason == "reanchor" else "EXPERT_PAUSED")

    def _expert_tick(self, vr: VRIntervention, *, due: bool) -> None:
        active = self.phase == "EXPERT"
        next_step = self.scheduler.next_step_ns
        if self.phase == "EXPERT_PAUSED":
            if due:
                row = obs.read_vr_observation(
                    self.channels, self.robot, include_payloads=False, deadline_ns=self.control_deadline(next_step)
                )
                self._expert_sample_valid(row)
            return
        if active and self.hand_interrupted(None):
            self._begin_hold("TAKEOVER_PENDING")
            active = False
        if not due:
            if not active and not self.robot.arm_hold_pending:
                vr.recovery.observe(deadline_ns=self.control_deadline(next_step))
            return
        sampling = active or vr.recovery.after_ns is not None
        if not vr.tracking.started and (not sampling or self.robot.arm_hold_pending):
            return
        deadline = self.control_deadline(next_step, reserve_hand=sampling)
        row = obs.read_vr_observation(
            self.channels, self.robot, include_payloads=sampling and self.inputs.record_rgbd, deadline_ns=deadline
        )
        if not self._expert_sample_valid(row):
            return
        if not active and sampling:
            vr_expiry = self.vr_expiry_ns(row.control_timestamp_ns, row.vr)
            deadline = self.control_deadline(min(next_step, vr_expiry), reserve_hand=True)
        decision = vr.target(row, active=active, deadline_ns=deadline)
        if self._control_changed() or self.duration_expired():
            return
        if isinstance(decision, str):
            self._expert_pause(decision, row)
            return
        self.check_motion()
        self.check_recording()
        if issue := vr.source_issue(row):
            self._expert_pause(issue, row)
            return
        if self.hand_interrupted(self.hand_hold_ns):
            self._begin_hold("TAKEOVER_PENDING")
            return
        if not self._expert_sample_valid(row):
            return
        expires = self.vr_deadline(row.control_timestamp_ns, row.vr)
        if expires is None:
            if not self.finished:
                self._begin_hold("EXPERT_PAUSED")
            return

        target, initial = decision
        try:
            assert target.command is not None
            submission = self.submit_target(
                target.command,
                source="expert",
                stream_from=row,
                arm_expires_ns=expires,
                submit_by_ns=self.deadline_ns,
                initial_state=initial,
            )
        except HandFeedbackGap:
            self._begin_hold("TAKEOVER_PENDING")
            return
        if submission is None:
            if not self.wait_vr(row, continuous=False) and not self._expert_expired():
                self._begin_hold("TAKEOVER_PENDING")
            return
        self.result.expert_submissions += 1
        self.trace.submitted(submission, self.scheduler.last_slot, row)
        self.commit_vr_action(row, submission, target)
        if not self.finished and not active:
            self.phase = "EXPERT"
            logger.info("人工控制已接管。")

    def _control_changed(self) -> bool:
        """V 由主线程处理。求解期间若收到了切换请求，本拍的旧动作就作废。"""
        if self.intervention is None:
            return False
        phase = self.phase
        self.session.poll_operator()
        return self.finished or self.phase != phase

    def _observe_return(self, row=None, *, deadline_ns: int | None = None) -> RobotState | None:
        """首次停稳后才允许预测，交还首步还要用求解后复核的实测。"""
        assert self.intervention is not None
        if (state := self.intervention.recovery.observe(row, deadline_ns=deadline_ns)) is not None:
            if row is not None:
                self.phase = "RETURNING"
            return state
        if self.phase == "RETURNING":
            self._begin_hold("RETURN_PENDING")
        return None

    def check_motion(self):
        if not self.motion.streaming_allowed(self.epoch):
            self.robot.check_motion_allowed()
            raise OperationCancelled("operation cancelled")

    def _poll_preparation(self, reason="cancelled before preparation", *, service_feedback=False):
        self.session.poll_operator()
        if service_feedback:
            self.robot.service_feedback()
        self.motion.require_hand_ready()
        if not self.motion.operation_current(self.epoch):
            raise OperationCancelled(reason)

    def initial_observation(self, after_ns, *, include_payloads):
        self._poll_preparation("initial observation cancelled")
        sample = self.inputs.read(self.channels, self.robot, "model" if include_payloads else "metadata")
        row = sample.model
        self.robot.service_feedback(row)
        if sample.recording_issue:
            return row, sample.recording_issue
        if issue := self.inputs.issue(row):
            return row, f"model_input_{issue}"
        if issue := obs.initial_joint_issue(row, self.robot, after_ns):
            return row, issue
        try:
            arm_reference_from_feedback(row.arm["qpos"][0], self.robot.arm_lower, self.robot.arm_upper)
        except PositionLimitError as exc:
            self.stop(str(exc), reason="failed")
            logger.warning("本轮未开始：%s；停稳后请检查起始姿态。", exc)
            return None
        return row, None

    def _truncate_recording(self, issue: str) -> None:
        assert self.recorder is not None
        self.recorder.truncate(issue)
        self.stop(issue)

    def _model_input_valid(self, row, *, before_submission: bool = False) -> bool:
        """采样后检查一次。等待或 IK 可能跨过反馈期限，提交前按原始时间复核。"""
        issue = self.inputs.issue(row)
        if issue and issue.startswith("hand_tactile_"):
            now = time.monotonic_ns()
            if self.tactile_wait_until_ns is None:
                self.tactile_wait_until_ns = now + int(INITIAL_STATE_TIMEOUT_S * 1e9)
            if now < self.tactile_wait_until_ns:
                self._begin_hold()
                return False
        else:
            self.tactile_wait_until_ns = None
        if issue is None:
            return not self._pause_if_interrupted(check_tracking=before_submission)
        if issue in ("hoi_unavailable", "hoi_stale"):
            self._begin_hold()
        else:
            context = "model_input before submission" if before_submission else "model_input"
            self.stop(f"{context}: {issue}")
        return False

    def stop(self, detail: str, *, reason: EndReason = "cancelled"):
        if self.finished:
            return
        ended_ns = time.monotonic_ns()
        self.motion.stop_signal.set()
        started_ns = self.scheduler.started_ns
        if started_ns is None:
            self.reason = "preparation_failed" if reason == "failed" else "start_cancelled"
        else:
            self.reason = reason
            self.result.duration_s = (ended_ns - started_ns) / 1e9
        self.termination_details = detail
        self._clear_policy_context()
        if self.inputs.hoi:
            assert self.channels is not None
            self.channels.request_hoi(active=False)

    def fail(self, stage: str, error: BaseException) -> None:
        preparing = self.scheduler.started_ns is None
        super().fail("preparation" if preparing and stage == "control" else stage, error)
        # 迟到的错误升级结果，保留首次停止的时间和操作原因。
        self.reason = "preparation_failed" if preparing else "failed"

    def report(self) -> None:
        """写盘和在途推理都收尾后，补齐已登记的试次结果。"""
        self.result.termination_reason = self.reason
        self.result.termination_details = self.termination_details
        self.result.discard_requested = self.save_recording is False
        if self.recorder is not None:
            self.result.raw = self.recorder.result()
        self.result.record_failures(self.submission_failures)
        self.result.errors = [error_detail(stage, exc) for stage, exc in self.errors]
        if not self.result.discard_requested:
            self.result.trace_path = self.trace.finish(self.robot.arm_goal_takes)
        self.result.log()
