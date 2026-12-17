"""单轮策略运行。观测历史和预测窗口仅在该轮有效。"""

import logging
import time
from collections import deque
from typing import Literal, cast

from dexmani_real.control.ik import IKReference, IKReferenceError
from dexmani_real.deploy.actions import ActionRejected, decode_action
from dexmani_real.deploy.dagger import VRIntervention, VRPause
from dexmani_real.deploy.results import RolloutResult, latency_ms, utc_now
from dexmani_real.deploy.scheduler import ActionScheduler, SelectedAction, WindowEnd
from dexmani_real.devices.commands import (
    ARM_HOLD,
    COMMAND_LEASE_NS,
    CommandSubmission,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    HoldResult,
    OperationCancelled,
    RobotCommand,
)
from dexmani_real.geometry.pose import DegenerateRotationError
from dexmani_real.geometry.robot_model import HandTargetRejected, PositionLimitError, arm_reference_from_feedback
from dexmani_real.runtime import observation as obs
from dexmani_real.runtime.episode import EndReason, Episode
from dexmani_real.storage.schema import tactile_calibration_flags
from dexmani_real.teleop.teleoperator import StartPoseRejected
from dexmani_real.utils.log import error_detail
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S

logger = logging.getLogger(__name__)

ARM_HOLD_REFRESH_S = 1.0
ControlPhase = Literal["RUNNING", "RESUMING", "TAKEOVER_PENDING", "EXPERT", "RETURN_PENDING", "RETURNING"]


class PolicyRollout(Episode):
    observation_timeout_reason = "failed"

    def __init__(self, session, *, index: int, epoch: int):
        super().__init__(session, epoch)
        self.channels = session.sensors.channels if session.sensors is not None else None
        self.model, self.inputs = session.model, session.inputs
        self.result = RolloutResult(index, submission_failures=self.submission_failures)
        info = self.inputs.info
        self.scheduler = ActionScheduler(
            self.runtime.execution, info.future_steps, target_deadline=self.target_deadline
        )
        # 设备快照有独立的只读载荷，历史窗口只持有引用，组帧交给模型线程。
        self.history: deque[obs.Observation] = deque(maxlen=info.n_obs_steps)
        self.inference_ns: list[int] = []
        self.submission_ages_ns: list[int] = []
        self.intervention = None
        if self.teleoperator is not None:
            self.intervention = VRIntervention(self.runtime, self.robot, self.teleoperator, self.channels)
        self.collection_source = "dagger_intervention" if self.intervention is not None else "policy_rollout"
        self.ik_reference: IKReference | None = None
        self.phase: ControlPhase = "RUNNING"
        self.next_arm_hold_ns: int  # 首次保持发布后，按实际发布时间续租。
        self.hand_hold = HoldResult()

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
                self.check_recording()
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
        session, inputs = self.session, self.inputs
        self._poll_preparation()
        self.robot.stop()
        # 待命时可重新校零，每轮按当前状态记录，两个触觉通道共用一次校准。
        if inputs.tactile_channels:
            flags = tactile_calibration_flags(self.robot.hand.tactile_calibration_metadata)
            self.result.tactile_calibration = flags
            for name in inputs.features.tactile_fields:
                expected = (inputs.info.data_processing or {}).get(name)
                if expected != flags:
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
        if inputs.record_raw:
            self._poll_preparation("cancelled before recorder start")
        started_ns = self.begin_control(
            inputs.info.task_name,
            control_hz=self.runtime.execution.control_hz,
            poll_operator=session.poll_operator,
            index=self.result.index,
        )
        if self.finished:
            return
        if started_ns is None:
            raise OperationCancelled("final admission declined")
        self.scheduler.started_ns = started_ns
        self.result.started_utc = utc_now()
        logger.info("第 %03d 轮开始，等待首个预测。", self.result.index)

    def run_control_tick(self) -> None:
        """在同一个时钟上执行人工示范或策略。只有完整提交才能更新控制参考。"""
        # 控制权切换不会取消正在计算的任务。即使人工持续控制也要核对其原期限。
        self.collect_model_task()
        if self.finished:
            return
        if self.phase not in ("RUNNING", "EXPERT"):
            self.refresh_hold()
        if self.phase in ("TAKEOVER_PENDING", "EXPERT"):
            assert self.intervention is not None
            try:
                self._expert_tick(self.intervention)
            except (StartPoseRejected, IKReferenceError, HandTargetRejected) as exc:
                self.stop(str(exc))
            return
        self._policy_tick()

    def _policy_tick(self) -> None:
        """每拍只读一次。等待时只检查来源，DAgger 在人工控制时另行录制。"""
        ready = self._policy_ready()
        if self.finished or self.advance_slot() is None:
            return
        payload = "record" if self.recorder is not None and self.intervention is None else "model"
        sample = self.inputs.read(self.channels, self.robot, payload if ready else "metadata")
        if sample.recording_issue:
            self._truncate_recording(sample.recording_issue)
            return
        row = sample.model
        if not self._model_input_valid(row) or not ready or not self._check_return(row):
            return

        submission = anchor = None
        try:
            if (selected := self._select_action(row)) is not None:
                command, anchor = decode_action(
                    selected.action,
                    self.robot,
                    solver=self.session.solver,
                    measured=row.arm["qpos"][0],
                    reference=self.ik_reference,
                    period_s=self.runtime.execution.control_dt_s,
                )
                submission = self._submit_policy(row, command, selected)
        except (DegenerateRotationError, ActionRejected) as exc:
            self.stop(f"action_rejected: {exc}")
            return
        except (IKReferenceError, HandTargetRejected, HandCommandUnconfirmed) as exc:
            self.stop(str(exc))
            return

        # 断段后首条完整提交前的空拍由录制器过滤。停止信号不能抹掉已提交动作。
        if sample.raw is not None:
            keep = submission is not None or not self.motion.stop_signal.is_set()
            if keep and not self.record_frame(sample.raw, submission):
                return
        if submission is None or self.duration_expired():
            return
        if anchor is not None:
            self.ik_reference = IKReference.from_submission(submission, anchor)

    def _policy_ready(self) -> bool:
        """拍间持续观察中断与停稳。交还后必须等首条完整提交才算恢复。"""
        if self._pause_if_interrupted() or (self.phase != "RUNNING" and self.hand_hold.confirmed_ns is None):
            return False
        if not self._check_return():
            return False
        # 作废动作不会中断模型线程，恢复前仍须收回原任务。
        request = self.model.request
        if request is not None and request is not self.scheduler.pending and not self.collect_model_task():
            return False
        if self.phase == "RETURN_PENDING":
            self.phase = "RETURNING"
        return True

    def _select_action(self, row) -> SelectedAction | None:
        """接纳观测，选取本拍动作并按需预取下一段预测。"""
        self.history.append(row)
        self.check_motion()
        if self.duration_expired():
            return None
        self.collect_model_task()
        if self.finished:
            return None
        decision = self.scheduler.select(time.monotonic_ns(), observation_ns=row.observation_timestamp_ns)
        if decision.window_end is not None:
            self._finish_expired_window(decision.window_end)
            return None
        if request := decision.request:
            if not self._model_input_valid(row, before="prediction"):
                return None
            self.check_motion()
            if time.monotonic_ns() < request.deadline_ns:
                self.model.predict(self.inputs, self.history, request)
            elif decision.selected is None:
                self.stop("prediction_expired")
                return None
        return decision.selected

    def _submit_policy(self, row, command: RobotCommand, selected: SelectedAction) -> CommandSubmission | None:
        """交还时在 IK 后再读一次停稳反馈。所有阻塞计算结束后复核本拍来源和时限。"""
        if not self._check_return():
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
        if now >= selected.submit_by_ns:
            return None
        submission = self.submit_target(
            command, min(now + COMMAND_LEASE_NS, selected.arm_expires_ns), submit_by_ns=selected.submit_by_ns
        )
        self.scheduler.commit()
        if self.phase == "RETURNING":
            self.result.policy_returns += 1
        self.phase = "RUNNING"
        self.result.policy_submissions += 1
        _, reply_ns = submission.action_timing
        if reply_ns:
            self.submission_ages_ns.append(reply_ns - selected.observation_ns)
        return submission

    def advance_slot(self) -> int | None:
        skipped = self.scheduler.advance(time.monotonic_ns())
        if skipped:
            self.history.clear()
            self.result.skipped_slots += skipped
            self.mark_gap()
        return skipped

    def collect_model_task(self, service=None) -> bool:
        """仅当模型空闲且本轮仍可继续时返回 True。段间也要收回被打断的预热。"""
        if self.model.idle:
            return not self.finished
        # 先取出原请求。即使已经交给人工，也要检查旧预测的期限并传播故障。
        request = self.model.request
        expired = request is not None and time.monotonic_ns() >= request.deadline_ns
        result = self.model.collect(service)
        if request is not None and result is not None:
            actions, finished_ns, duration_ns = result
            self.inference_ns.append(duration_ns)
            expired = not self.scheduler.resolve(request, actions, finished_ns=finished_ns)
        if expired:
            self.stop("prediction_expired")
        return self.model.idle and not self.finished

    def _finish_expired_window(self, end: WindowEnd) -> None:
        self.collect_model_task()
        if self.finished or self.scheduler.adopt_at_time(time.monotonic_ns()):
            return
        # Async / RTC 错过交接时保持并重新预测；推理本身超时则结束试次。
        if end == "prediction_expired":
            self.stop("prediction_expired")
        else:
            self.result.handoff_misses += 1
            self._begin_hold()

    def _pause_if_interrupted(self) -> bool:
        """控制拍之间或计算期间收到中断时，丢弃旧预测并沿用已有保持。"""
        if self._check_hand_feedback() and not self.inputs.tracking_unavailable(self.channels):
            return False
        self._begin_hold()
        return True

    def _check_hand_feedback(self) -> bool:
        """中断使正常确认失效。保留过流告警，防止 CRC 恢复提前触发重试。"""
        if not self.robot.hand_feedback_pending:
            return True
        if self.hand_hold.confirmed_ns is not None:
            self.hand_hold = HoldResult()
        return False

    def refresh_hold(self, *, start=False):
        previous = self.hand_hold.confirmed_ns
        hand_deadline_ns = self.target_deadline.expires_ns
        if start or time.monotonic_ns() >= self.next_arm_hold_ns:
            self.check_motion()
            state = self.robot.read_state()
            now = time.monotonic_ns()
            if not state.arm_fresh(self.runtime.arm, now):
                raise FeedbackUnavailable("device feedback: arm_feedback_stale")
            submission = self.submit_target(ARM_HOLD, now + COMMAND_LEASE_NS)
            hand_deadline_ns = submission.expires_ns
            self.next_arm_hold_ns = cast(int, submission.arm_published_ns) + int(ARM_HOLD_REFRESH_S * 1e9)
            # 正常回执跨臂续租沿用。告警只在下一次续租时重试，期间禁止恢复。
            if start or self.hand_hold.status == "overcurrent":
                self.hand_hold = HoldResult()
        if self._check_hand_feedback() and self.hand_hold.status == "unconfirmed":
            self.hand_hold = self.robot.hold_hand(deadline_ns=hand_deadline_ns, check_abort=self.check_motion)
            if self.hand_hold.status == "unconfirmed" and not self.robot.hand_feedback_pending:
                raise FeedbackUnavailable("XHand position hold not confirmed")

        if self.intervention is not None and (start or previous != self.hand_hold.confirmed_ns):
            self.intervention.reset_standstill(confirmed=self.hand_hold.confirmed_ns is not None)

    def _clear_policy_context(self) -> None:
        self.history.clear()
        self.scheduler.clear()
        self.ik_reference = None

    def _begin_hold(self, phase: Literal["RESUMING", "TAKEOVER_PENDING", "RETURN_PENDING"] = "RESUMING") -> None:
        """离开实际控制时才断段、发布保持。再次中断只丢弃尚未执行的预测。"""
        previous = self.phase
        # 交还期间失去反馈要重新累计停稳，其余策略中断等待新观测。
        if phase == "RESUMING" and previous in ("RETURN_PENDING", "RETURNING"):
            phase = "RETURN_PENDING"
        self._clear_policy_context()
        self.phase = phase
        if previous in ("RUNNING", "EXPERT"):
            self.mark_gap()
            self.refresh_hold(start=True)
        elif self.intervention is not None and phase != "RESUMING":
            self.intervention.reset_standstill(confirmed=self.hand_hold.confirmed_ns is not None)
        if phase == "TAKEOVER_PENDING":
            assert self.intervention is not None
            self.intervention.begin(recovering=previous in ("TAKEOVER_PENDING", "EXPERT"))

    def toggle_intervention(self) -> None:
        if self.intervention is None or self.finished or self.scheduler.started_ns is None:
            return
        if self.motion.stop_signal.is_set() or self.duration_expired():
            return
        if self.phase in ("RUNNING", "RESUMING", "RETURNING"):
            if self.inputs.tracking_unavailable(self.channels):
                self._begin_hold()
                return
            self.result.takeover_requests += 1
            self._begin_hold("TAKEOVER_PENDING")
        elif self.phase == "EXPERT" and not self._expert_expired():
            self._begin_hold("RETURN_PENDING")
            logger.info("交还策略，保持至首条新预测提交。")

    def _expert_expired(self) -> bool:
        if self.phase == "EXPERT" and self.target_deadline.expired(time.monotonic_ns()):
            self.stop("target_expired")
            return True
        return False

    def _expert_sample_valid(self, row) -> bool:
        row.require_feedback(self.runtime.arm, self.runtime.hand)
        if issue := obs.camera_issue(row.camera, self.runtime.camera, now_ns=time.monotonic_ns()):
            self._truncate_recording(issue)
            return False
        return True

    def _expert_pause(self, reason: VRPause) -> None:
        # 重复帧不续租。旧目标能覆盖下一拍时只断段，否则立即保持。
        if reason == "wait":
            return
        if reason == "repeat" and not self.target_deadline.expired(time.monotonic_ns() + self.scheduler.dt_ns):
            self.mark_gap()
        elif not self._expert_expired():
            self._begin_hold("TAKEOVER_PENDING")

    def _expert_tick(self, vr: VRIntervention) -> None:
        active = self.phase == "EXPERT"
        if self._expert_expired():
            return
        if pause := vr.before_tick(active=active):
            self._expert_pause(pause)
            self.advance_slot()
            return

        assert self.recorder is not None
        skipped = self.advance_slot()
        if skipped is None:
            return
        row = obs.read_vr_observation(self.channels, self.robot)
        if not self._expert_sample_valid(row):
            return
        target = vr.target(row, active=active, skipped=skipped)
        if isinstance(target, str):
            self._expert_pause(target)
            return

        self.check_motion()
        self.recorder.check_error()
        command = vr.checked_command(row, target, active=active)
        if self.duration_expired():
            return
        expires = self.vr_deadline(row.control_timestamp_ns)
        if expires is None or not self._expert_sample_valid(row):
            return
        if isinstance(command, str):
            self._expert_pause(command)
            return

        # 求解期间旧推理可能失败或超时。仍在途时，两个设备都须在原期限内提交。
        self.collect_model_task()
        if self.finished:
            return
        submit_by = self.model.request.deadline_ns if self.model.request else None
        submission = self.submit_target(command, expires, submit_by_ns=submit_by)
        self.result.expert_submissions += 1
        if self.commit_teleop_action(row, submission, target) and not active:
            self.phase = "EXPERT"
            self.result.expert_entries += 1
            logger.info("人工控制已接管。")

    def _check_return(self, row=None) -> bool:
        if self.phase not in ("RETURN_PENDING", "RETURNING"):
            return True
        assert self.intervention is not None
        if self.intervention.observe_standstill(row):
            return True
        if self.phase == "RETURNING":
            self._clear_policy_context()
            self.phase = "RETURN_PENDING"
        return False

    def check_motion(self):
        if not self.motion.streaming_allowed(self.epoch):
            self.robot.check_motion_allowed()
            raise OperationCancelled("operation cancelled")

    def _poll_preparation(self, reason="cancelled before preparation", *, service_feedback=False):
        self.session.poll_operator()
        if service_feedback:
            self.robot.service_feedback()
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

    def _model_input_valid(self, row, *, before: str | None = None) -> bool:
        """等待或 IK 可能跨过反馈期限，预测和提交前按原始时间复核整帧。"""
        issue = self.inputs.issue(row)
        if issue is None:
            return before is None or not self._pause_if_interrupted()
        if issue in ("hoi_unavailable", "hoi_stale"):
            self._begin_hold()
        else:
            context = f"model_input before {before}" if before else "model_input"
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
        self.result.termination_details = detail
        self._clear_policy_context()
        if self.inputs.hoi:
            assert self.channels is not None
            self.channels.request_hoi(active=False)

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
        self.result.inference_ms = {"count": len(self.inference_ns), **latency_ms(self.inference_ns)}
        self.result.observation_to_submission_ms = latency_ms(self.submission_ages_ns)
        return self.result
