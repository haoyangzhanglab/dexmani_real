"""单轮策略运行。观测历史和预测窗口仅在该轮有效。"""

import logging
import time
from collections import deque
from typing import Literal, cast

import numpy as np

from dexmani_real.control.ik import IKReference, IKReferenceError
from dexmani_real.data.schema import tactile_calibration_flags
from dexmani_real.experiments.dagger import VRIntervention
from dexmani_real.experiments.episode import EndReason, Episode
from dexmani_real.experiments.results import RolloutResult, utc_now
from dexmani_real.geometry.pose import DegenerateRotationError
from dexmani_real.geometry.robot_model import HandTargetRejected, PositionLimitError, arm_reference_from_feedback
from dexmani_real.policy.actions import ActionRejected, decode_action
from dexmani_real.policy.scheduler import ActionScheduler, SelectedAction, WindowEnd
from dexmani_real.robot.commands import (
    COMMAND_LEASE_NS,
    CommandSubmission,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    OperationCancelled,
    RobotCommand,
)
from dexmani_real.sensors import observation as obs
from dexmani_real.utils.log import error_detail
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S

logger = logging.getLogger(__name__)

ARM_HOLD_REFRESH_S = 1.0
ControlPhase = Literal[
    "RUNNING", "RESUMING", "HOI_HOLD", "TAKEOVER_PENDING", "EXPERT", "RETURN_PENDING", "RETURNING", "RETURN_HOI_HOLD"
]
HOI_RESUME: dict[ControlPhase, ControlPhase] = {"HOI_HOLD": "RESUMING", "RETURN_HOI_HOLD": "RETURN_PENDING"}


class PolicyRollout(Episode):
    observation_timeout_reason = "failed"

    def __init__(self, session, *, index: int, epoch: int):
        super().__init__(session, epoch)
        self.channels = session.sensors.channels if session.sensors is not None else None
        self.model, self.inputs = session.model, session.inputs
        self.result = RolloutResult(index, submission_failures=self.submission_failures)
        info = self.inputs.info
        self.history: deque[dict[str, np.ndarray]] = deque(maxlen=info.n_obs_steps)
        self.execution = self.runtime.execution
        self.scheduler = ActionScheduler(self.execution, info.future_steps)
        self.intervention = VRIntervention(self) if self.teleoperator is not None else None
        self.collection_source = "dagger_intervention" if self.intervention is not None else "policy_rollout"
        self.ik_reference: IKReference | None = None
        self.phase: ControlPhase = "RUNNING"
        self.next_arm_hold_ns: int  # 首次保持发布后，按实际发布时间续租。
        self.hand_hold_ns: int | None = None  # 保持期间以手部确认时间为恢复下限。
        self.prediction_durations_ns: list[int] = []

    def run_control(self):
        poll_operator = self.session.poll_operator
        try:
            self.prepare()
            while not self.finished:
                timeout = min(0.005, max(0, self.scheduler.next_step_ns - time.monotonic_ns()) / 1e9)
                poll_operator(timeout=timeout)
                self.robot.service_feedback()
                if self.finished:
                    break
                self.check_motion()
                if self.recorder is not None:
                    self.recorder.check_error()
                if not self.duration_expired():
                    self.run_control_tick()
        except OperationCancelled as exc:
            # 取消不能掩盖同时发生的设备或 worker 故障。
            self.robot.check_health()
            poll_operator()
            preparing = self.scheduler.started_ns is None
            if preparing and self.motion.operation_current(self.epoch) and not isinstance(exc, FeedbackUnavailable):
                raise
            self.stop(str(exc))

    def prepare(self):
        logger.info("Policy preparing")
        session, inputs = self.session, self.inputs
        self._poll_preparation()
        self.robot.stop()
        # 待命时可重新校零，每轮按当前状态记录，两个触觉通道共用一次校准。
        if inputs.features.tactile_fields or session.recording_dir is not None:
            flags = tactile_calibration_flags(self.robot.hand.tactile_calibration_metadata)
            self.result.tactile_calibration = flags
            for name in inputs.features.tactile_fields:
                expected = (inputs.info.data_processing or {}).get(name)
                if expected != flags:
                    logger.warning("请核对触觉校准条件，训练数据=%s，本轮=%s", expected or "未知", flags)
                    break
        if inputs.needs.hoi:
            assert self.channels is not None
            self.channels.request_hoi(self.result.index)
        timeout_s = 120.0 if inputs.needs.hoi else INITIAL_STATE_TIMEOUT_S
        row = self.wait_for_observation(timeout_s=timeout_s, include_payloads=not self.model.warmed_up)
        if row is None:
            return
        if not self.model.warmed_up:
            self.model.warmup(
                inputs,
                inputs.extract_frame(row),
                execution=self.execution,
                service=lambda: self._poll_preparation("policy warmup cancelled", warmup=True),
            )
        if session.recording_dir is not None:
            self._poll_preparation("cancelled before recorder start")
        started_ns = self.begin_control(
            inputs.info.task_name,
            control_hz=1 / self.execution.control_dt_s,
            poll_operator=session.poll_operator,
            index=self.result.index,
        )
        if self.finished:
            return
        if started_ns is None:
            raise OperationCancelled("final admission declined")
        self.scheduler.started_ns = started_ns
        self.result.started_utc = utc_now()
        logger.info("Policy control loop started; waiting for the first prediction")

    def run_control_tick(self) -> None:
        """在同一个时钟上执行人工示范或策略。只有完整提交才能更新控制参考。"""
        if self.phase not in ("RUNNING", "EXPERT"):
            self.refresh_hold()
        if self.phase in ("TAKEOVER_PENDING", "EXPERT"):
            assert self.intervention is not None
            self.intervention.step(self)
            return

        if (observations := self._policy_observation()) is None:
            return
        row, recording = observations
        submission = anchor = None
        try:
            if (selected := self._select_action(row)) is not None:
                command, anchor = decode_action(
                    selected.action,
                    self.robot,
                    solver=self.session.solver,
                    measured=row.arm["qpos"][0],
                    reference=self.ik_reference,
                    period_s=self.execution.control_dt_s,
                )
                if (deadline := self._policy_deadline(row, selected)) is not None:
                    submission = self.submit_action(command, expires_ns=deadline, selected=selected)
        except (DegenerateRotationError, ActionRejected) as exc:
            self.stop(f"action_rejected: {exc}")
            return
        except (IKReferenceError, HandTargetRejected, HandCommandUnconfirmed) as exc:
            self.stop(str(exc))
            return

        # 仅连续运行时保留等待预测的空拍，保持和交接不写入示范。
        if recording is not None:
            keep = submission is not None or (self.phase == "RUNNING" and not self.motion.stop_signal.is_set())
            if keep and not self.record_frame(recording, submission):
                return
        if submission is None or self.duration_expired():
            return
        if anchor is not None:
            self.ik_reference = IKReference.from_submission(submission, anchor)
        self.phase = "RUNNING"

    def _policy_observation(self) -> tuple[obs.Observation, obs.Observation | None] | None:
        """返回本拍模型观测和可选录制帧。DAgger 只在人工示范时录制。"""
        returning = self.phase in ("RETURN_PENDING", "RETURNING")
        if returning:
            settled = self._check_return()
            if self.phase == "RETURN_PENDING":
                # 等停稳时也要回收在途预测。两者都就绪时，本拍就能取新观测。
                if not self._poll_prediction() or not settled:
                    if not self.finished:
                        self.advance_slot()
                    return None
                self.phase = "RETURNING"
        self._pause_if_interrupted()
        if self.phase in HOI_RESUME and self.hand_hold_ns is not None:
            self._resume_after_hoi(returning)
            return None

        waiting = self.phase != "RUNNING" and self.hand_hold_ns is None
        recorder = self.recorder if self.intervention is None and not waiting else None
        if self.advance_slot(recorder) is None or waiting:
            self._poll_prediction()
            return None
        if self.scheduler.pending is None and not self._poll_prediction():
            return None
        row, raw = self.inputs.read(self.channels, self.robot, "record" if recorder is not None else "model")
        if not self.sources_valid(raw) or (returning and not self._check_return(row)):
            return None
        return row, raw if recorder is not None else None

    def _select_action(self, row) -> SelectedAction | None:
        """接纳观测，选取本拍动作并按需预取下一段预测。"""
        if not self._model_input_valid(row):
            return None
        self.history.append(self.inputs.extract_frame(row))
        self.check_motion()
        if self.duration_expired():
            return None
        self._poll_prediction()
        decision = self.scheduler.select(time.monotonic_ns())
        if decision.window_end is not None:
            self._finish_expired_window(decision.window_end)
            return None
        if request := decision.request:
            if not self._model_input_valid(row, before="prediction"):
                return None
            if time.monotonic_ns() < request.deadline_ns:
                # 回收旧预测和选取窗口期间，操作员可能已撤销本轮控制。
                self.check_motion()
                self.model.predict(self.inputs, tuple(self.history), request, durations_ns=self.prediction_durations_ns)
            elif decision.selected is None:
                self.stop("prediction_expired")
        return decision.selected

    def _policy_deadline(self, row, selected: SelectedAction) -> int | None:
        """交还时在 IK 后再读一次停稳反馈。所有阻塞计算结束后复核本拍来源和时限。"""
        if self.phase == "RETURNING" and not self._check_return():
            return None
        late = self.scheduler.mode == "sync" and time.monotonic_ns() >= selected.submit_by_ns
        if late and self.motion.operation_current(self.epoch):
            self.robot.check_health()
            self.stop("prediction_expired")
            return None
        self.check_motion()
        if self.duration_expired() or not self._model_input_valid(row, before="submission"):
            return None
        now = time.monotonic_ns()
        if end := self.scheduler.window_end(now):
            self._finish_expired_window(end)
            return None
        if self.scheduler.async_slot_elapsed(now):
            return None
        return now + COMMAND_LEASE_NS

    def submit_action(
        self, command: RobotCommand, *, expires_ns: int, selected: SelectedAction | None = None
    ) -> CommandSubmission:
        # HOLD 和人工动作也必须在旧目标到期前发布。新目标有自己的有效期。
        if selected is None:
            submit_by_ns, arm_expires_ns = self.scheduler.submit_by_ns(expires_ns), expires_ns
        else:
            submit_by_ns = min(expires_ns, selected.submit_by_ns)
            arm_expires_ns = min(expires_ns, selected.arm_expires_ns)
        submission = self.robot.send_action(
            command, expires_ns=submit_by_ns, arm_expires_ns=arm_expires_ns, on_failure=self.record_submission_failure
        )
        self.scheduler.commit(arm_expires_ns, policy=selected is not None)
        return submission

    def advance_slot(self, recorder=None) -> int | None:
        """只有正在录制的控制来源才需在跳拍后另起一段。"""
        skipped = self.scheduler.advance(time.monotonic_ns())
        if skipped:
            self.history.clear()
            self.result.skipped_slots += skipped
            if recorder is not None:
                recorder.mark_gap()
        return skipped

    def _poll_prediction(self) -> bool:
        """回收推理并返回线程是否空闲。失效任务只检查原截止时间，不接纳动作。"""
        request = self.model.inflight
        if request is None:
            return True
        checked_ns = time.monotonic_ns()
        future = self.model.poll()
        if future is not None:
            actions, checked_ns = future.result()
            request.resolve(actions, checked_ns)
        # 已作废的请求也要在原期限内结束，不能靠接管延长其计算时间。
        if request is not self.scheduler.pending and checked_ns >= request.deadline_ns:
            self.stop("prediction_expired")
            return False
        return future is not None

    def _finish_expired_window(self, end: WindowEnd) -> None:
        polled_ns = time.monotonic_ns()
        idle = self._poll_prediction()
        if self.scheduler.adopt_at_time(time.monotonic_ns()):
            return
        # Async / RTC 错过交接时保持并重新预测；推理本身超时则结束试次。
        pending = self.scheduler.pending
        missed = pending is not None and pending.result is None and (idle or polled_ns >= pending.deadline_ns)
        if end == "prediction_expired" or missed:
            self.stop("prediction_expired")
        else:
            self._hold_policy()

    def _resume_after_hoi(self, returning: bool) -> None:
        """本拍只读元数据。交还时同拍恢复沿用停稳窗口，跨拍后重新确认停稳。"""
        row, raw = self.inputs.read(self.channels, self.robot, "metadata")
        if not self.sources_valid(raw):
            return
        valid = self._model_input_valid(row)
        if self.finished:
            return
        idle = self._poll_prediction()
        if self.finished:
            return
        self.advance_slot()
        if valid and idle:
            self.phase = "RETURNING" if returning else HOI_RESUME[self.phase]

    def _pause_if_interrupted(self) -> bool:
        """控制拍之间或计算期间收到中断时，丢弃旧预测并沿用已有保持。"""
        if self.phase in HOI_RESUME:
            return True
        if self.inputs.needs.hoi and obs.check_hoi_status(self.channels, self.runtime):
            self._hold_policy(wait_for_hoi=True)
        elif self.robot.hand_feedback_pending:
            self.hand_hold_ns = None
            self._hold_policy()
        else:
            return False
        return True

    def _hold_policy(self, *, wait_for_hoi: bool = False):
        # 首条恢复动作提交前的再次中断仍是同一段保持。续期与过流重试由 refresh_hold 负责。
        entering = self.phase == "RUNNING"
        if entering and self.recorder is not None:
            self.recorder.mark_gap()
        self._clear_policy_context()
        if wait_for_hoi:
            self.phase = "RETURN_HOI_HOLD" if self.phase == "RETURNING" else "HOI_HOLD"
        elif entering:
            self.phase = "RESUMING"
        if entering:
            self.refresh_hold(start=True)

    def refresh_hold(self, *, start=False):
        hand_deadline_ns = self.scheduler.arm_expires_ns
        if start or time.monotonic_ns() >= self.next_arm_hold_ns:
            self.check_motion()
            state = self.robot.read_state()
            now = time.monotonic_ns()
            if not state.arm_fresh(self.runtime.arm, now):
                raise FeedbackUnavailable("device feedback: arm_feedback_stale")
            submission = self.submit_action(RobotCommand(arm_hold=True), expires_ns=now + COMMAND_LEASE_NS)
            hand_deadline_ns = submission.expires_ns
            self.next_arm_hold_ns = cast(int, submission.arm_published_ns) + int(ARM_HOLD_REFRESH_S * 1e9)
            # 只有臂目标需要续租。手部位置已确认时保留停稳窗口，过流告警在本拍重试。
            if start or self.robot.hand_hold_overcurrent:
                self.hand_hold_ns = None
        if self.robot.hand_feedback_pending:
            self.hand_hold_ns = None
        elif self.hand_hold_ns is None:
            if self.robot.hold_hand(deadline_ns=hand_deadline_ns, check_abort=self.check_motion):
                self.hand_hold_ns = time.monotonic_ns()
            elif not self.robot.hand_feedback_pending:
                raise FeedbackUnavailable("XHand position hold not confirmed")

        if (vr := self.intervention) is not None:
            # 只有交接需要累计停稳时间。续租且手部确认未中断时保留原窗口。
            handover = self.phase in ("TAKEOVER_PENDING", "RETURN_PENDING", "RETURNING")
            confirmed = handover and self.hand_hold_ns is not None
            if start or confirmed != (vr.handover_hold_ns is not None):
                vr.reset_standstill(confirmed)

    def _clear_policy_context(self):
        """清除控制侧上下文，等在途推理回收后再重置模型。"""
        self.history.clear()
        self.scheduler.clear()
        self.ik_reference = None

    def toggle_intervention(self) -> None:
        vr = self.intervention
        if vr is None or self.finished or self.scheduler.started_ns is None:
            return
        if self.motion.stop_signal.is_set() or self.duration_expired():
            return
        if self.phase in ("RUNNING", "RESUMING", "RETURNING"):
            self._clear_policy_context()
            vr.handover(self, to_expert=True)
        elif self.phase == "EXPERT":
            vr.handover(self, to_expert=False)

    def _check_return(self, row=None) -> bool:
        vr = cast(VRIntervention, self.intervention)
        if vr.observe_standstill(self.hand_hold_ns, row):
            return True
        if self.phase == "RETURNING":
            self._clear_policy_context()
            self.phase = "RETURN_PENDING"
        return False

    def check_motion(self):
        if not self.motion.streaming_allowed(self.epoch):
            self.robot.check_motion_allowed()
            raise OperationCancelled("operation cancelled")

    def _poll_preparation(self, reason="cancelled before preparation", *, warmup=False):
        self.session.poll_operator()
        if warmup:
            self.robot.service_feedback()
        if not self.motion.operation_current(self.epoch):
            raise OperationCancelled(reason)

    def initial_observation(self, after_ns, *, include_payloads):
        self._poll_preparation("initial observation cancelled")
        row, raw = self.inputs.read(self.channels, self.robot, "model" if include_payloads else "metadata")
        self.robot.service_feedback(row)
        if issues := row.feedback_issues(self.runtime.arm, self.runtime.hand):
            return row, "device feedback: " + "; ".join(issues)
        if issues := obs.check_observation(row, self.runtime, self.inputs.needs):
            return row, "model_input_" + issues[0]
        if self.session.recording_dir is not None and (raw_issue := self._recording_issue(raw)):
            return row, raw_issue
        if issue := obs.initial_joint_issue(row, self.robot, after_ns):
            return row, issue
        try:
            arm_reference_from_feedback(row.arm["qpos"][0], self.robot.arm_lower, self.robot.arm_upper)
        except PositionLimitError as exc:
            self.stop(str(exc), reason="failed")
            logger.warning("本轮未开始：%s；停稳后请检查起始姿态。", exc)
            return None
        return row, None

    def _recording_issue(self, row, *, live=False) -> str:
        # 策略只要求采集时相机可用，人工控制在求解结束时还需复核。
        now = None if live else row.observation_timestamp_ns
        return "; ".join(obs.check_observation(row, self.runtime, obs.RAW_RECORDING_NEEDS, now_ns=now))

    def sources_valid(self, row, *, live=False) -> bool:
        row.require_feedback(self.runtime.arm, self.runtime.hand)
        if self.recorder is not None and (issue := self._recording_issue(row, live=live)):
            self.recorder.recording_truncated_reason = issue
            self.stop(issue)
            return False
        return True

    def _model_input_valid(self, row, *, before: str | None = None) -> bool:
        """采样时已检查关节。投影和 IK 可能跨过反馈期限，预测和提交前按原始时间复核。"""
        if before is not None:
            row.require_feedback(self.runtime.arm, self.runtime.hand)
        issues = obs.check_observation(row, self.runtime, self.inputs.needs)
        if not issues:
            return before is None or not self._pause_if_interrupted()
        if obs.is_recoverable_hoi_failure(issues):
            if self.phase not in HOI_RESUME:
                self._hold_policy(wait_for_hoi=True)
        else:
            context = f"model_input before {before}" if before else "model_input"
            self.stop(context + ": " + "; ".join(issues))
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
        self.result.termination_details = detail
        self._clear_policy_context()
        if self.inputs.needs.hoi:
            assert self.channels is not None
            self.channels.request_hoi(0)

    def fail(self, stage: str, error: BaseException) -> None:
        preparing = self.scheduler.started_ns is None
        super().fail("preparation" if preparing and stage == "control" else stage, error)
        # 迟到的错误升级结果，保留首次停止的时间和操作原因。
        self.reason = "preparation_failed" if preparing else "failed"

    def snapshot_result(self) -> RolloutResult:
        """试次结束时将录制结果和统计量写入独立的实验记录。"""
        self.result.termination_reason = self.reason
        self.result.discard_requested = self.save_recording is False
        if self.recorder is not None:
            self.result.raw = self.recorder.result()
        self.result.errors = [error_detail(stage, exc) for stage, exc in self.errors]
        self.result.summarize_inference(self.prediction_durations_ns)
        return self.result
