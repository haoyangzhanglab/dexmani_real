"""单轮策略运行。观测历史和预测窗口仅在该轮有效。"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, cast

import numpy as np

from dexmani_real.control.ik import IKReference, IKReferenceError
from dexmani_real.data.schema import tactile_calibration_flags
from dexmani_real.deployment.actions import ActionRejected, decode_action
from dexmani_real.deployment.dagger import VRIntervention
from dexmani_real.deployment.scheduler import ActionScheduler, SelectedAction, WindowEnd
from dexmani_real.geometry.pose import DegenerateRotationError
from dexmani_real.geometry.robot_model import HandTargetRejected, PositionLimitError, arm_reference_from_feedback
from dexmani_real.robot.commands import (
    COMMAND_LEASE_NS,
    CommandSubmission,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    OperationCancelled,
    RobotCommand,
)
from dexmani_real.runtime.observation import (
    RAW_RECORDING_NEEDS,
    VR_RECORDING_NEEDS,
    Observation,
    check_hoi_status,
    check_observation,
    initial_joint_issue,
    is_recoverable_hoi_failure,
    read_observation,
)
from dexmani_real.runtime.session import EndReason, Episode
from dexmani_real.teleop.controller import StartPoseRejected
from dexmani_real.utils.log import error_detail
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S, percentiles_ms

logger = logging.getLogger(__name__)

ARM_HOLD_REFRESH_S = 1.0
ControlPhase = Literal[
    "RUNNING", "RESUMING", "HOI_HOLD", "TAKEOVER_PENDING", "EXPERT", "RETURN_PENDING", "RETURNING", "RETURN_HOI_HOLD"
]
HOI_RESUME: dict[ControlPhase, ControlPhase] = {"HOI_HOLD": "RESUMING", "RETURN_HOI_HOLD": "RETURN_PENDING"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RolloutResult:
    index: int
    started_utc: str | None = None
    duration_s: float = 0.0
    termination_reason: str | None = None
    termination_details: str | None = None
    errors: list[dict] = field(default_factory=list)
    raw: dict | None = None
    tactile_calibration: dict[str, bool | None] | None = None
    submission_failures: list[dict] = field(default_factory=list)
    skipped_slots: int = 0
    inference_ms: dict[str, int | float | None] = field(default_factory=dict)
    discard_requested: bool = False


class PolicyRollout(Episode):
    observation_timeout_reason = "failed"

    def __init__(self, session, *, index: int, epoch: int):
        super().__init__(session, epoch)
        self.channels = session.sensors.channels if session.sensors is not None else None
        self.model, self.inputs = session.model, session.inputs
        self.result = RolloutResult(index)
        info = self.inputs.info
        self.history: deque[dict[str, np.ndarray]] = deque(maxlen=info.n_obs_steps)
        self.scheduler = ActionScheduler(session.runtime.execution, info.future_steps)
        self.intervention = VRIntervention(session, self.scheduler.dt_ns) if self.controller is not None else None
        self.collection_source = "dagger_intervention" if self.intervention is not None else "policy_rollout"
        self.ik_reference: IKReference | None = None
        self.phase: ControlPhase = "RUNNING"
        self.next_arm_hold_ns: int  # 首次保持发布后，按实际发布时间续租。
        self.hand_hold_ns: int | None = None  # 保持期间以手部确认时间为恢复下限。
        self.retired_deadline_ns: int | None = None  # 已失效但尚未回收的预测的原始截止时间。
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
        self._poll_preparation("cancelled before preparation")
        self.robot.stop()
        # 待命时可重新校零，每轮按当前状态记录，两个触觉通道共用一次校准。
        if inputs.tactile_fields or session.recording_dir is not None:
            flags = tactile_calibration_flags(self.robot.hand.tactile_calibration_metadata)
            self.result.tactile_calibration = flags
            for name in inputs.tactile_fields:
                expected = (inputs.info.data_processing or {}).get(name)
                if expected != flags:
                    logger.warning("请核对触觉校准条件，训练数据=%s，本轮=%s", expected or "未知", flags)
                    break
        if inputs.needs.hoi:
            self._request_hoi(self.result.index)
        warmup_needed = not self.model.warmed_up
        timeout_s = 120.0 if inputs.needs.hoi else INITIAL_STATE_TIMEOUT_S
        row = self.wait_for_observation(timeout_s=timeout_s, include_payloads=warmup_needed)
        if row is None:
            return
        if warmup_needed:
            self.model.warmup(
                inputs, inputs.extract_frame(row), execution=self.runtime.execution, service=self._service_warmup
            )
        if session.recording_dir is not None:
            self._poll_preparation("cancelled before recorder start")
        started_ns = self.begin_control(
            inputs.info.task_name,
            control_hz=1 / self.runtime.execution.control_dt_s,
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
            self._run_expert_tick(cast(VRIntervention, self.intervention))
            return

        if (observations := self._policy_observation()) is None:
            return
        row, recording = observations
        submission = anchor = None
        try:
            if selected := self._select_action(row):
                command, anchor = decode_action(
                    selected.action,
                    self.robot,
                    solver=self.session.solver,
                    measured=row.arm["qpos"][0],
                    reference=self.ik_reference,
                    period_s=self.runtime.execution.control_dt_s,
                )
                if (deadline := self._policy_deadline(row, selected)) is not None:
                    submission = self.submit_action(command, expires_ns=deadline, selected=selected)
        except (DegenerateRotationError, ActionRejected) as exc:
            self.stop(f"action_rejected: {exc}")
            return
        except (IKReferenceError, HandTargetRejected, HandCommandUnconfirmed) as exc:
            self.stop(str(exc))
            return

        # 完整回执先入队。仅连续运行时保留等待预测的空拍。
        if recording is not None:
            keep = submission is not None or (self.phase == "RUNNING" and not self.motion.stop_signal.is_set())
            if keep and not self.record_frame(recording, submission):
                return
        if submission is None or self.duration_expired():
            return
        if anchor is not None:
            self.ik_reference = IKReference.from_submission(submission, anchor)
        self.phase = "RUNNING"

    def _policy_observation(self) -> tuple[Observation, Observation | None] | None:
        """返回本拍模型观测和可选录制帧。DAgger 只在人工示范时录制。"""
        if self.phase in ("RETURN_PENDING", "RETURNING"):
            settled = self._check_return()
            if self.phase == "RETURN_PENDING":
                # 等停稳时也要回收在途预测。两者都就绪时，本拍就能取新观测。
                if not self._poll_prediction() or not settled:
                    if not self.finished:
                        self._advance_slot()
                    return None
                self.phase = "RETURNING"

        returning = self.phase == "RETURNING"
        self._pause_if_interrupted()
        if self.phase in HOI_RESUME and self.hand_hold_ns is not None:
            self._resume_after_hoi(returning)
            return None

        waiting = self.phase != "RUNNING" and self.hand_hold_ns is None
        recorder = self.recorder if self.intervention is None and not waiting else None
        if self._advance_slot(recorder) is None or waiting:
            self._poll_prediction()
            return None
        if self.retired_deadline_ns is not None and not self._poll_prediction():
            return None
        row, raw = self.inputs.read(self.channels, self.robot, "record" if recorder is not None else "model")
        if not self._sources_valid(raw) or (returning and not self._check_return(row)):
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
        request = decision.request
        if request is None:
            return decision.selected
        if not self._model_input_valid(row, before="prediction"):
            return None
        if time.monotonic_ns() >= request.deadline_ns:
            if decision.selected is None:
                self.stop("prediction_expired")
            return decision.selected
        # 回收旧预测和选取窗口期间，操作员可能已撤销本轮控制。
        self.check_motion()
        self.model.predict(
            self.inputs,
            tuple(self.history),
            request,
            execution=self.runtime.execution,
            reset_episode=self.scheduler.reset_pending,
            durations_ns=self.prediction_durations_ns,
        )
        self.scheduler.query = request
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
            submit_by_ns = self.scheduler.submit_by_ns(expires_ns)
            arm_expires_ns = expires_ns
        else:
            submit_by_ns = min(selected.submit_by_ns, expires_ns)
            arm_expires_ns = min(selected.arm_expires_ns, expires_ns)
        recorder = self.recorder
        record = recorder.submission_failures.append if recorder is not None else self._record_failure
        submission = self.robot.send_action(
            command, expires_ns=submit_by_ns, arm_expires_ns=arm_expires_ns, on_failure=record
        )
        self.scheduler.commit(arm_expires_ns, policy=selected is not None)
        return submission

    def _record_failure(self, event: dict) -> None:
        self.result.submission_failures.append(event)
        logger.error("策略试次 %d 提交故障：%s", self.result.index, event)

    def _advance_slot(self, recorder=None) -> int | None:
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
        if self.model.future is None:
            return True
        deadline = self.retired_deadline_ns
        checked_ns = time.monotonic_ns()  # 仍在执行时按轮询起点判定，排除轮询后的抢占时间。
        if (future := self.model.poll()) is not None:
            self.retired_deadline_ns = None
            actions, checked_ns = future.result()
            if deadline is None:
                self.scheduler.receive(actions, checked_ns)
        if deadline is not None and checked_ns >= deadline:
            self.stop("prediction_expired")
            return False
        return future is not None

    def _finish_expired_window(self, end: WindowEnd) -> None:
        polled_ns = time.monotonic_ns()
        idle = self._poll_prediction()
        if self.scheduler.adopt_at_time(time.monotonic_ns()):
            return
        # Async / RTC 错过交接时保持并重新预测；推理本身超时则结束试次。
        query = self.scheduler.query
        missed = query is not None and query.result is None and (idle or polled_ns >= query.deadline_ns)
        if end == "prediction_expired" or missed:
            self.stop("prediction_expired")
        else:
            self._hold_policy()

    def _resume_after_hoi(self, returning: bool) -> None:
        """本拍只读元数据。交还时同拍恢复沿用停稳窗口，跨拍后重新确认停稳。"""
        row, raw = self.inputs.read(self.channels, self.robot, "metadata")
        if not self._sources_valid(raw):
            return
        valid = self._model_input_valid(row)
        if self.finished:
            return
        idle = self._poll_prediction()
        if not self.finished:
            self._advance_slot()
            if valid and idle:
                self.phase = "RETURNING" if returning else HOI_RESUME[self.phase]

    def _pause_if_interrupted(self) -> bool:
        """控制拍之间或计算期间收到中断时，丢弃旧预测并沿用已有保持。"""
        if self.phase in HOI_RESUME:
            return True
        if self.inputs.needs.hoi and check_hoi_status(self.channels, self.runtime):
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
        if self.scheduler.query is not None and self.model.future is not None:
            self.retired_deadline_ns = self.scheduler.query.deadline_ns
        self.history.clear()
        self.scheduler.clear()
        self.ik_reference = None

    def toggle_intervention(self) -> None:
        vr = self.intervention
        if vr is None or self.finished or self.scheduler.started_ns is None or self.motion.stop_signal.is_set():
            return
        if self.duration_expired():
            return
        if self.phase in ("RUNNING", "RESUMING", "RETURNING"):
            self._clear_policy_context()
            self._handover(vr, "TAKEOVER_PENDING")
        elif self.phase == "EXPERT":
            self._handover(vr, "RETURN_PENDING")

    def _handover(self, vr: VRIntervention, phase: Literal["TAKEOVER_PENDING", "RETURN_PENDING"]):
        """离开连续示范时断段，复用已确认的保持。重新锚定不改变续租时钟。"""
        previous = self.phase
        if previous == "EXPERT":
            if self._expert_expired():
                return
            assert self.recorder is not None
            self.recorder.mark_gap()
        if phase == "RETURN_PENDING":
            self.controller.clear()
        if previous != "TAKEOVER_PENDING":
            self.phase = phase
            self.refresh_hold(start=previous in ("RUNNING", "EXPERT"))
        if phase == "TAKEOVER_PENDING":
            vr.begin(recovering=previous in ("TAKEOVER_PENDING", "EXPERT"))
        else:
            logger.info("交还策略，保持至首条新预测提交。")

    def _check_return(self, row=None) -> bool:
        vr = cast(VRIntervention, self.intervention)
        if vr.observe_standstill(self.hand_hold_ns, row):
            return True
        if self.phase == "RETURNING":
            self._clear_policy_context()
            self.phase = "RETURN_PENDING"
        return False

    def _expert_expired(self, expires_ns: int | None = None) -> bool:
        now = time.monotonic_ns()
        lease_expired = self.phase == "EXPERT" and self.scheduler.arm_expired(now)
        if lease_expired or (expires_ns is not None and now >= expires_ns):
            self.stop("target_expired")
            return True
        return False

    def _run_expert_tick(self, vr: VRIntervention):
        active = self.phase == "EXPERT"
        if not active:
            vr.observe_standstill(self.hand_hold_ns)
        elif self._expert_expired():
            return
        if self.hand_hold_ns is None or self.robot.hand_feedback_pending:
            if active:
                self._handover(vr, "TAKEOVER_PENDING")
            else:
                vr.reset_anchor()
            self._advance_slot()
            return
        skipped = self._advance_slot(self.recorder if active else None)
        if skipped is None:
            return
        if skipped and not active:
            vr.reset_anchor()
        assert self.recorder is not None
        row = read_observation(self.channels, self.robot, needs=VR_RECORDING_NEEDS)
        if not self._sources_valid(row, vr=vr):
            return
        try:
            sample = vr.update(row, self.hand_hold_ns, active=active)
            if sample == "ready":
                self._submit_expert_target(vr, row, self.recorder)
            elif sample == "jump" or (
                active and self.scheduler.arm_expired(time.monotonic_ns() + self.scheduler.dt_ns)
            ):
                # 跳变立即保持。重复帧不能续租，最迟在原目标过期前一拍保持。
                self._handover(vr, "TAKEOVER_PENDING")
            elif active:
                self.recorder.mark_gap()
        except (StartPoseRejected, IKReferenceError, HandTargetRejected) as exc:
            self.stop(str(exc))

    def _submit_expert_target(self, vr: VRIntervention, row, recorder):
        taking_over = self.phase == "TAKEOVER_PENDING"
        target = self.controller.compute_target(row, control_ns=time.monotonic_ns())
        self.check_motion()
        recorder.check_error()
        command = target.command
        settled = not taking_over or command is None or vr.observe_standstill(self.hand_hold_ns)
        # 首条目标需要额外读取停稳反馈，完成后再复核租期和 VR 连接。
        if self.duration_expired():
            return
        expires = row.control_timestamp_ns + int(self.controller.config.target_max_age_s * 1e9)
        if self._expert_expired(expires) or not self._sources_valid(row, vr=vr):
            return
        if command is None:
            logger.warning("VR 目标被拒绝，重新锚定：%s", target.reason)
            self._handover(vr, "TAKEOVER_PENDING")
            return
        if not settled:
            vr.reset_tracking()
            return
        submission = self.submit_action(command, expires_ns=expires)
        if not self.record_frame(row, submission):
            return
        self.controller.commit(submission, target)
        if taking_over:
            self.phase = "EXPERT"
            logger.info("人工控制已接管。")

    def check_motion(self):
        if not self.motion.operation_current(self.epoch) or self.motion.stop_signal.is_set():
            self.robot.check_motion_allowed()
            raise OperationCancelled("operation cancelled")

    def _poll_preparation(self, reason: str) -> None:
        self.session.poll_operator()
        if not self.motion.operation_current(self.epoch):
            raise OperationCancelled(reason)

    def _service_warmup(self):
        self.session.poll_operator()
        self.robot.service_feedback()
        if not self.motion.operation_current(self.epoch):
            raise OperationCancelled("policy warmup cancelled")

    def _request_hoi(self, episode_id: int) -> None:
        channels = self.channels
        assert channels is not None
        channels.hoi_request.write(
            episode_id=episode_id, after_ns=time.monotonic_ns(), after_sequence=channels.camera_ring.latest_sequence
        )

    def initial_observation(self, after_ns, *, include_payloads):
        self._poll_preparation("initial observation cancelled")
        row, raw = self.inputs.read(self.channels, self.robot, "model" if include_payloads else "metadata")
        self.robot.service_feedback(row)
        if issues := row.feedback_issues(self.runtime.arm, self.runtime.hand):
            return row, "device feedback: " + "; ".join(issues)
        if issues := check_observation(row, self.runtime, self.inputs.needs):
            return row, "model_input_" + issues[0]
        if self.session.recording_dir is not None and (
            issues := check_observation(raw, self.runtime, RAW_RECORDING_NEEDS, now_ns=raw.observation_timestamp_ns)
        ):
            return row, "; ".join(issues)
        if issue := initial_joint_issue(row, self.robot, after_ns):
            return row, issue
        try:
            arm_reference_from_feedback(row.arm["qpos"][0], self.robot.arm_lower, self.robot.arm_upper)
        except PositionLimitError as exc:
            self.stop(str(exc), reason="failed")
            logger.warning("本轮未开始：%s；停稳后请检查起始姿态。", exc)
            return None
        return row, None

    def _sources_valid(self, row, *, vr: VRIntervention | None = None) -> bool:
        # 关节始终按当前时间复核。策略录制检查采集时刻的相机，人工示范在求解后也须新鲜。
        row.require_feedback(self.runtime.arm, self.runtime.hand)
        now_ns = row.observation_timestamp_ns if vr is None else None
        if self.recorder is not None and (
            issues := check_observation(row, self.runtime, RAW_RECORDING_NEEDS, now_ns=now_ns)
        ):
            self.recorder.recording_truncated_reason = "; ".join(issues)
            self.stop(self.recorder.recording_truncated_reason)
            return False
        if vr is not None and not vr.valid_source(row, active=self.phase == "EXPERT"):
            if self.phase == "EXPERT":
                self._handover(vr, "TAKEOVER_PENDING")
            return False
        return True

    def _model_input_valid(self, row, *, before: str | None = None) -> bool:
        """采样时已检查关节。投影和 IK 可能跨过反馈期限，预测和提交前按原始时间复核。"""
        if before is not None:
            row.require_feedback(self.runtime.arm, self.runtime.hand)
        issues = check_observation(row, self.runtime, self.inputs.needs)
        if not issues:
            return before is None or not self._pause_if_interrupted()
        if is_recoverable_hoi_failure(issues):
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
            self._request_hoi(0)

    def fail(self, stage: str, error: BaseException) -> None:
        preparing = self.scheduler.started_ns is None
        super().fail("preparation" if preparing and stage == "control" else stage, error)
        # 迟到的错误升级结果，保留首次停止的时间和操作原因。
        self.reason = "preparation_failed" if preparing else "failed"

    def snapshot_result(self) -> RolloutResult:
        """试次结束时将录制结果和统计量写入独立的实验记录。"""
        self.result.termination_reason = self.reason
        self.result.discard_requested = self.recording_decision == "discard"
        if self.recorder is not None:
            self.result.raw = self.recorder.result()
        self.result.errors = [error_detail(stage, exc) for stage, exc in self.errors]
        durations = self.prediction_durations_ns
        self.result.inference_ms = {"count": len(durations), **percentiles_ms(durations)}
        return self.result
