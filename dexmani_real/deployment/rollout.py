"""单段策略运行；持有结果与 recorder，由 Session 编排资源收尾。"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from dexmani_real.control.ik import IKReference, IKReferenceError, prepare_reference
from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.deployment.inference import wait_for_model
from dexmani_real.deployment.scheduler import ActionScheduler
from dexmani_real.geometry.pose import (
    EEF_POSE_DIM,
    DegenerateRotationError,
    Pose,
    rot6d_to_quat_wxyz,
)
from dexmani_real.ipc.sensors import read_camera_frame
from dexmani_real.robot.commands import (
    COMMAND_LEASE_NS,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    HandTargetRejected,
    OperationCancelled,
    RobotCommand,
    arm_reference_from_feedback,
)
from dexmani_real.robot.model import ARM_DOF
from dexmani_real.robot.xhand.feedback import expire_tactile
from dexmani_real.runtime.lifecycle import TrialRecording
from dexmani_real.runtime.observation import (
    RAW_RECORDING_NEEDS,
    arm_feedback_fresh,
    check_device_feedback,
    check_hoi_status,
    check_observation,
    is_recoverable_hoi_failure,
    joints_sampled_since,
    read_observation,
)
from dexmani_real.runtime.state import INITIAL_STATE_TIMEOUT_S, RunEndReason
from dexmani_real.utils.log import error_detail
from dexmani_real.utils.timing import percentiles_ms

if TYPE_CHECKING:
    from dexmani_real.data.recorder import CollectionSource
    from dexmani_real.deployment.scheduler import SelectedAction, WindowEnd
    from dexmani_real.robot.commands import CommandSubmission
    from dexmani_real.runtime.observation import Observation

logger = logging.getLogger(__name__)

HOLD_REFRESH_S = 1.0
# XHand 额定范围内 |q| < 2 rad，最大 float32 间距为 2⁻²³ rad。
# 给训练目标转型和仿射反归一化留两个间距，覆盖 DDIM 构造例的 1.49e-7 rad 端点误差。
MODEL_HAND_ROUNDOFF_RAD = 2 * np.finfo(np.float32).eps


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class EpisodeResult:
    index: int
    started_utc: str | None = None
    duration_s: float = 0.0
    termination_reason: str | None = None
    termination_details: str | None = None
    errors: list[dict] = field(default_factory=list)
    raw: dict | None = None
    submission_failures: list[dict] = field(default_factory=list)
    skipped_slots: int = 0
    inference_ms: dict[str, int | float | None] = field(default_factory=dict)
    discard_requested: bool = False


class Rollout:
    collection_source: CollectionSource = "policy_rollout"
    record_policy_rows = True

    def __init__(
        self, runtime_state, runtime, policy_info, *, episode_cancel_epoch: int, robot,
        observations,
        sensors, action_mapper, model, max_duration_s: float | None,
        index, output_dir, record_raw, effective_parameters, camera_snapshot=None,
    ):
        self.runtime_state = runtime_state
        self.runtime = runtime
        self.policy_info = policy_info
        self.robot, self.sensors = robot, sensors
        model_needs = observations.needs
        self.observations = observations
        # 派生 Ring 只提供模型图像，Raw RGB-D 由相机 Ring 提供。
        self.read_raw_camera = record_raw and (model_needs.hoi or model_needs.point_cloud)
        self.action_mapper, self.model = action_mapper, model
        self.recording = TrialRecording(runtime_state)
        self.output_dir, self.record_raw = output_dir, record_raw
        self.result = EpisodeResult(index)
        self.errors: list[tuple[str, BaseException]] = []
        self.camera_snapshot = camera_snapshot
        self.effective_parameters = effective_parameters
        self.max_duration_ns = int(max_duration_s * 1e9) if max_duration_s is not None else None
        self.episode_cancel_epoch = episode_cancel_epoch
        self.history: deque[dict[str, np.ndarray]] = deque(maxlen=policy_info.n_obs_steps)
        self.scheduler = ActionScheduler(self.runtime.execution, policy_info.future_steps)
        self.preparation_issue: str | None = None
        self.ik_reference: IKReference | None = None
        self.state: Literal["RUNNING", "HOI_HOLD", "RESUMING"] = "RUNNING"
        self.next_hold_ns = 0
        self.hand_hold_pending = False
        self.retired_deadline_ns: int | None = None  # 已失效但尚未回收的预测的原始截止时间。
        self.prediction_durations_ns: list[int] = []

    @property
    def finished(self):
        return self.result.termination_reason is not None

    def recording_issue(self, row):
        issues = check_observation(
            row, self.runtime, RAW_RECORDING_NEEDS, now_ns=row.observation_timestamp_ns,
        )
        return "; ".join(issues) if issues else None

    def _request_hoi(self, episode_id: int) -> None:
        channels = self.sensors.channels
        channels.hoi_request.write(
            episode_id=episode_id, after_ns=time.monotonic_ns(),
            after_sequence=channels.camera_ring.latest_sequence,
        )

    def stop(self, detail, *, run_end_reason=RunEndReason.CANCELLED):
        if self.finished:
            return
        ended_ns = time.monotonic_ns()
        self.runtime_state.motion.stop_signal.set()
        started_ns = self.scheduler.started_ns
        self.result.duration_s = (ended_ns - started_ns) / 1e9 if started_ns is not None else 0.0
        self.result.termination_reason = (
            run_end_reason.value if started_ns is not None
            else "preparation_failed" if self.preparation_issue or run_end_reason is RunEndReason.FAILED
            else "start_cancelled"
        )
        self.result.termination_details = detail
        self._clear_policy_context()
        if self.observations.needs.hoi:
            self._request_hoi(0)

    def snapshot_result(self) -> EpisodeResult:
        """活动 Recorder 提供当前快照，释放后保留最后的完整结果。"""
        if self.recording.discard_requested is not None:
            self.result.discard_requested = self.recording.discard_requested
        self.result.raw = self.recording.raw_result()
        self.result.errors = [error_detail(stage, exc) for stage, exc in self.errors]
        durations = self.prediction_durations_ns
        self.result.inference_ms = {"count": len(durations), **percentiles_ms(durations)}
        return self.result

    def record_error(self, stage: str, error: BaseException) -> None:
        if isinstance(error, KeyboardInterrupt):
            self.runtime_state.motion.request_emergency_stop()
        if all(exc is not error for _, exc in self.errors):
            self.errors.append((stage, error))

    def fail(self, stage: str, error: BaseException) -> None:
        self.record_error(stage, error)
        with self.runtime_state.motion.cleanup_stage(self.errors, "episode_stop"):
            self.stop(None, run_end_reason=RunEndReason.FAILED)
        self.result.termination_reason = "failed" if self.scheduler.started_ns is not None else "preparation_failed"

    def run(self, *, poll_operator):
        """运行结束先停设备；段间及最终资源收尾由 Session 编排。"""
        primary_error = None
        try:
            try:
                self.prepare(poll_operator)
                while not self.finished:
                    timeout = min(0.005, max(0, self.scheduler.next_step_ns - time.monotonic_ns()) / 1e9)
                    poll_operator(timeout=timeout)
                    self.robot.service_feedback()
                    self.step()
            except OperationCancelled as exc:
                # 取消不能掩盖同时发生的设备或 worker 故障。
                self.robot.check_health()
                poll_operator()
                if (not isinstance(exc, FeedbackUnavailable) and self.scheduler.started_ns is None
                        and self.runtime_state.motion.operation_current(self.episode_cancel_epoch)):
                    raise
                self.stop(str(exc))
        except BaseException as exc:
            primary_error = exc
            self.fail("control" if self.scheduler.started_ns is not None else "preparation", exc)
            raise
        finally:
            try:
                self.robot.stop()
            except BaseException as exc:
                self.fail("stop", exc)
                if primary_error is None:
                    raise
        return self.result

    def preparation_valid(self):
        valid = self.runtime_state.motion.operation_current(self.episode_cancel_epoch)
        if not valid:
            self.robot.check_health()
        return valid

    def read_observations(
        self, *, include_visual_payloads=True, include_raw_payloads=True,
    ) -> tuple[Observation, Observation]:
        """共享关节采样；模型使用派生观测时，Raw 独立读取相机。"""
        needs = self.observations.needs
        if self.record_raw and not self.read_raw_camera and (include_raw_payloads or not needs.camera_fields):
            # 仅录制需要相机时，准备阶段仍读时间戳供准入检查。
            needs = RAW_RECORDING_NEEDS
            include_visual_payloads = include_visual_payloads and include_raw_payloads
        row = read_observation(
            self.sensors.channels,
            self.robot,
            needs=needs,
            include_visual_payloads=include_visual_payloads,
        )
        raw = row
        if self.read_raw_camera:
            camera_fields = (
                RAW_RECORDING_NEEDS.camera_fields if include_visual_payloads and include_raw_payloads else ()
            )
            camera = read_camera_frame(self.sensors.channels, fields=camera_fields)
            observed_ns = time.monotonic_ns()
            hand = expire_tactile(row.hand, max_age_s=self.runtime.hand.tactile_max_age_s, now_ns=observed_ns)
            raw = replace(
                row, hand=hand, camera=camera, point_cloud=None, pointcloud_valid=None,
                hoi=None, observation_timestamp_ns=observed_ns,
            )
        return row, raw

    def start_observation(self, poll_operator, *, after_ns=None, initial_hoi=False, warmup_payloads=False):
        timeout_s = 120.0 if initial_hoi else INITIAL_STATE_TIMEOUT_S
        until = time.monotonic_ns() + int(timeout_s * 1e9)
        include_visual_payloads = False
        while True:
            poll_operator()
            if not self.preparation_valid():
                raise OperationCancelled("initial observation cancelled")
            self.robot.service_feedback()
            row, raw = self.read_observations(
                include_visual_payloads=include_visual_payloads, include_raw_payloads=False,
            )
            devices = check_device_feedback(row, self.runtime)
            model_issues = check_observation(row, self.runtime, self.observations.needs)
            issue = ("device feedback: " + "; ".join(devices)) if devices else (
                "model_input_" + model_issues[0] if model_issues else None
            )
            if self.record_raw:
                recording_issue = self.recording_issue(raw)
                issue = issue or recording_issue
            joints_ready = joints_sampled_since(row, after_ns, hand_enabled=self.runtime.hand.enabled)
            ready = issue is None and joints_ready and not self.robot.hand_feedback_pending
            if time.monotonic_ns() >= until:
                self.preparation_issue = issue or (
                    "initial_observation_timeout" if ready else "initial_joint_feedback_unavailable"
                )
                logger.warning("本轮未开始：%s；等待停止与收尾。", self.preparation_issue)
                return None
            if ready:
                if warmup_payloads and not include_visual_payloads:
                    # 预热要用模型载荷，重读后仍按本轮截止时间与来源检查准入。
                    include_visual_payloads = True
                    continue
                self.preparation_issue = None
                break
            include_visual_payloads = False
            time.sleep(0.005)
        if self.policy_info.action_mode == "eef":
            try:
                self.action_mapper.solver.measured_reference(row.arm["qpos"][0])
            except IKReferenceError as exc:
                self.preparation_issue = str(exc)
                logger.warning("本轮未开始：%s；等待停止与收尾后检查起始姿态。", exc)
                return None
        else:
            arm_reference_from_feedback(
                row.arm["qpos"][0], self.runtime.arm.joint_limit_lower, self.runtime.arm.joint_limit_upper,
            )
        return row

    def prepare(self, poll_operator):
        logger.info("Policy preparing")
        poll_operator()
        if not self.preparation_valid():
            raise OperationCancelled("cancelled before preparation")
        self.robot.stop()
        if self.observations.needs.hoi:
            self._request_hoi(self.result.index)
        # 所有策略共用首次试次的有效观测预热，之后复用会话内模型。
        initial_hoi = self.observations.needs.hoi
        warmup_needed = not self.model.warmed_up
        row = self.start_observation(poll_operator, initial_hoi=initial_hoi, warmup_payloads=warmup_needed)
        if row is None:
            self.stop(self.preparation_issue)
            return
        if warmup_needed:
            execution = self.runtime.execution
            kwargs = ({"rtc_delay": execution.prefetch_steps, "rtc_guidance_cap": execution.rtc_guidance_cap}
                      if execution.mode == "rtc" else {})
            self.model.warmup(
                (self.observations.project(row),) * self.policy_info.n_obs_steps,
                **kwargs,
            )

            def service_warmup():
                poll_operator()
                self.robot.service_feedback()
                if not self.preparation_valid():
                    raise OperationCancelled("policy warmup cancelled")

            wait_for_model(self.model, stage="policy warmup", service=service_warmup)
        if self.record_raw:
            poll_operator()
            if not self.preparation_valid():
                raise OperationCancelled("cancelled before recorder start")
            self.recording.recorder = EpisodeRecorder(
                self.output_dir, control_hz=1 / self.runtime.execution.control_dt_s, hand=self.robot.hand,
            )
            self.recording.recorder.start(
                task_label=self.policy_info.task_name, collection_source=self.collection_source,
                camera_snapshot=self.camera_snapshot, effective_parameters=self.effective_parameters,
                episode_index=self.result.index,
            )
            # writer 初始化期间设备保持停止，准备运动前重新等候新反馈。
            if self.start_observation(poll_operator, after_ns=time.monotonic_ns()) is None:
                self.stop(self.preparation_issue)
                return
        poll_operator()
        if not self.preparation_valid():
            raise OperationCancelled("cancelled before streaming preparation")
        self.robot.prepare_streaming(self.episode_cancel_epoch, poll_operator=poll_operator)
        if self.start_observation(poll_operator) is None:
            self.stop(self.preparation_issue)
            return
        started_ns = self.runtime_state.admit_control(self.episode_cancel_epoch)
        if started_ns is None:
            self.robot.check_health()
            raise OperationCancelled("final admission declined")
        self.scheduler.started_ns = started_ns
        self.result.started_utc = utc_now()
        logger.info("Policy control loop started; waiting for the first prediction")

    def _poll_prediction(self) -> None:
        deadline = self.retired_deadline_ns
        # 用同一次轮询的起点判断超时，避免把轮询后的线程抢占算作推理超时。
        expired = deadline is not None and time.monotonic_ns() >= deadline
        future = self.model.poll()
        if future is None:
            if expired:
                self.stop("prediction_expired")
            return
        self.retired_deadline_ns = None
        actions, finished_ns = future.result()
        if deadline is None:
            self.scheduler.receive(actions, finished_ns)
        elif finished_ns >= deadline:
            self.stop("prediction_expired")

    def _finish_expired_window(self, end: WindowEnd) -> None:
        polled_ns = time.monotonic_ns()
        self._poll_prediction()
        if self.scheduler.adopt_at_time(time.monotonic_ns()):
            return
        if end == "prediction_expired":
            self.stop(end)
            return
        query = self.scheduler.query
        if (
            query is not None
            and query.result is None
            and (polled_ns >= query.deadline_ns or self.model.future is None)
        ):
            self.stop("prediction_expired")
            return
        self._hold_policy("RESUMING")

    def _select_action(self) -> SelectedAction | None:
        now = time.monotonic_ns()
        decision = self.scheduler.select(now)
        if decision.window_end is not None:
            self._finish_expired_window(decision.window_end)
            return None
        request = decision.request
        if request is not None:
            prefix = request.prefix
            kwargs = {} if prefix is None else {
                "rtc_prefix": prefix, "delay_steps": request.delay_steps,
                "rtc_guidance_cap": self.runtime.execution.rtc_guidance_cap,
            }
            rows = tuple(self.history)
            self.check_motion()
            if time.monotonic_ns() < request.deadline_ns:
                self.model.predict(rows, reset_episode=self.scheduler.reset_pending,
                                   durations_ns=self.prediction_durations_ns, **kwargs)
                self.scheduler.accept_request(request)
            elif decision.selected is None:
                self.stop("prediction_expired")
        return decision.selected

    def check_motion(self):
        if (not self.runtime_state.motion.operation_current(self.episode_cancel_epoch)
                or self.runtime_state.motion.stop_signal.is_set()):
            self.robot.check_motion_allowed()
            raise OperationCancelled("operation cancelled")

    def sample_observation(self, *, include_visual_payloads=True) -> tuple[Observation, Observation]:
        row, raw = self.read_observations(
            include_visual_payloads=include_visual_payloads, include_raw_payloads=self.record_policy_rows,
        )
        self._require_device_feedback(row)
        return row, raw

    def _require_device_feedback(self, row):
        issues = check_device_feedback(row, self.runtime)
        if issues:
            raise FeedbackUnavailable("device feedback: " + "; ".join(issues))

    def update_history(self, row):
        """收集有效控制采样，历史不足时重复段首。"""
        issues = check_observation(row, self.runtime, self.observations.needs)
        if issues:
            self._observation_failure(issues, "model_input")
            return False
        projected = self.observations.project(row)
        if not self.history:
            self.history.extend([projected] * self.policy_info.n_obs_steps)
        else:
            self.history.append(projected)
        return True

    def duration_expired(self):
        if (
            self.scheduler.started_ns is not None
            and not self.finished
            and self.max_duration_ns is not None
            and time.monotonic_ns() >= self.scheduler.started_ns + self.max_duration_ns
        ):
            self.stop("duration_timeout", run_end_reason=RunEndReason.DURATION_COMPLETE)
            return True
        return False

    def _model_hand_target(self, hand):
        lower = np.asarray(self.runtime.hand.qpos_min_rad)
        upper = np.asarray(self.runtime.hand.qpos_max_rad)
        rounded = np.clip(hand, lower, upper)
        within_roundoff = (hand >= lower - MODEL_HAND_ROUNDOFF_RAD) & (hand <= upper + MODEL_HAND_ROUNDOFF_RAD)
        return np.where(within_roundoff, rounded, hand)

    def prepare_command(self, action, row) -> tuple[RobotCommand, np.ndarray | None] | None:
        anchor = None
        try:
            if self.policy_info.action_mode == "joint":
                decoded = self.action_mapper.map_joint(action[:ARM_DOF], self._model_hand_target(action[ARM_DOF:]))
            else:
                try:
                    rotation = rot6d_to_quat_wxyz(action[3:EEF_POSE_DIM])
                except DegenerateRotationError as exc:
                    self.stop(f"action_rejected: {exc}")
                    return None
                pose = Pose(action[:3], rotation)
                reference = prepare_reference(
                    self.action_mapper.solver, self.ik_reference, row.arm["qpos"][0],
                    control_ns=time.monotonic_ns(),
                    period_s=self.runtime.execution.control_dt_s,
                )
                _, _, anchor, _ = reference
                decoded = self.action_mapper.map_eef(pose, self._model_hand_target(action[EEF_POSE_DIM:]), reference)
        except IKReferenceError as exc:
            self.stop(str(exc))
            return None
        if decoded.arm_qpos is None:
            self.stop(f"action_rejected: {decoded.rejection_reason}")
            return None
        command = RobotCommand(decoded.arm_qpos, decoded.hand_qpos)
        # IK 结束时旧目标可能已触发 Owner 停止，观测也可能同时过期。
        if (self.scheduler.mode == "sync" and self.scheduler.window_end(time.monotonic_ns()) == "prediction_expired"
                and self.runtime_state.motion.operation_current(self.episode_cancel_epoch)):
            self.robot.check_health()
            self.stop("prediction_expired")
            return None
        self.check_motion()
        if self.duration_expired():
            return None
        self._require_device_feedback(row)
        issues = check_observation(row, self.runtime, self.observations.needs)
        if issues:
            self._observation_failure(issues, "model_input before submission")
            return None
        if self.observations.needs.hoi:
            issues = check_hoi_status(self.sensors.channels, self.runtime)
            if issues:
                self._enter_hoi_hold()
                return None
        return command, anchor

    def _observation_failure(self, issues, context):
        if is_recoverable_hoi_failure(issues):
            self._enter_hoi_hold()
        else:
            self.stop(context + ": " + "; ".join(issues))

    def _clear_policy_context(self):
        """清除控制侧上下文，等在途推理回收后再重置模型。"""
        if self.scheduler.query is not None and self.model.future is not None:
            self.retired_deadline_ns = self.scheduler.query.deadline_ns
        self.history.clear()
        self.scheduler.clear()
        self.ik_reference = None

    def _enter_hoi_hold(self):
        if self.state != "HOI_HOLD":
            self._hold_policy("HOI_HOLD")

    def _hold_policy(self, state: Literal["HOI_HOLD", "RESUMING"]):
        # 首条恢复动作提交前的再次中断仍属于同一个采集断段。
        if self.state == "RUNNING" and self.recording.recorder is not None:
            self.recording.recorder.mark_gap()
        self._clear_policy_context()
        self.state = state
        self.next_hold_ns = 0
        self._refresh_hold()

    def _submit_action(
        self, command: RobotCommand, *, expires_ns: int, arm_expires_ns: int | None = None,
    ) -> CommandSubmission:
        recorder = self.recording.recorder
        record = recorder.submission_failures.append if recorder is not None else self._record_failure
        return self.robot.send_action(
            command, expires_ns=expires_ns, arm_expires_ns=arm_expires_ns, on_failure=record,
        )

    def _record_failure(self, event: dict) -> None:
        self.result.submission_failures.append(event)
        logger.error("策略试次 %d 提交故障：%s", self.result.index, event)

    def _submit_arm_hold(self) -> int:
        self.check_motion()
        state = self.robot.read_state()
        now = time.monotonic_ns()
        if not arm_feedback_fresh(state, self.runtime, now):
            raise FeedbackUnavailable("device feedback: arm_feedback_stale")
        submission = self._submit_action(RobotCommand(arm_hold=True), expires_ns=now + COMMAND_LEASE_NS)
        return cast(int, submission.arm_published_ns)

    def _refresh_hold(self):
        if time.monotonic_ns() >= self.next_hold_ns:
            published = self._submit_arm_hold()
            self.next_hold_ns = published + int(HOLD_REFRESH_S * 1e9)
            self.hand_hold_pending = True
        if self.robot.hand_feedback_pending:
            self.hand_hold_pending = True
        elif self.hand_hold_pending:
            self.hand_hold_pending = not self.robot.hold_hand(check_abort=self.check_motion)
            if self.hand_hold_pending and not self.robot.hand_feedback_pending:
                raise FeedbackUnavailable("XHand position hold not confirmed")

    def step(self):
        """由 run 在反馈服务与健康检查成功后调用。"""
        recorder = self.recording.recorder
        if self.finished:
            return
        self.check_motion()
        if recorder is not None:
            recorder.check_error()
        if self.duration_expired():
            return
        if self.observations.needs.hoi and self.state != "HOI_HOLD":
            issues = check_hoi_status(self.sensors.channels, self.runtime)
            if issues:
                self._enter_hoi_hold()
        if self.state != "RUNNING":
            self._refresh_hold()
        elif self.robot.hand_feedback_pending:
            self._hold_policy("RESUMING")
        if self.hand_hold_pending:
            # 包括保持过程中再次中断的恢复预测。
            self._clear_policy_context()
            self._advance_control_slot()
            self._poll_prediction()
            return
        if self.state == "HOI_HOLD":
            # 即使旧推理未完成，也不能掩盖设备或其他输入故障。
            # 暂停不构建模型历史或追加 Raw，仅读取视觉来源元数据检查时效。
            row, raw = self.sample_observation(include_visual_payloads=False)
            quality_issue = self.recording_issue(raw) if recorder is not None else None
            if quality_issue is not None:
                self.stop(quality_issue)
                return
            issues = check_observation(row, self.runtime, self.observations.needs)
            if issues and not is_recoverable_hoi_failure(issues):
                self.stop("model_input: " + "; ".join(issues))
                return
            self._poll_prediction()
            if self.finished:
                return
            self._advance_control_slot()
            if not issues and self.model.future is None:
                self.state = "RESUMING"
            return
        self.step_control()

    def _advance_control_slot(self) -> int | None:
        skipped = self.scheduler.advance(time.monotonic_ns())
        if skipped:
            self.history.clear()
            self.result.skipped_slots += skipped
        return skipped

    def step_control(self):
        recorder = self.recording.recorder
        skipped = self._advance_control_slot()
        if skipped is None:
            self._poll_prediction()
            return
        if skipped and self.record_policy_rows and recorder is not None:
            recorder.mark_gap()
        if self.retired_deadline_ns is not None:
            self._poll_prediction()
            if self.finished or self.model.future is not None:
                return
        row, raw = self.sample_observation()
        quality_issue = self.recording_issue(raw) if recorder is not None else None
        submission = None

        def append_row():
            if not self.record_policy_rows:
                return
            still_running = (
                self.state == "RUNNING" and not self.finished and not self.runtime_state.motion.stop_signal.is_set()
            )
            if recorder is not None and (submission is not None or quality_issue is not None or still_running):
                issue = recorder.append(raw, submission, quality_issue=quality_issue)
                if issue is not None:
                    self.stop(issue)

        with self.recording.control_tick(append_row, self.errors):
            try:
                if quality_issue is not None:
                    self.stop(quality_issue)
                    return
                if not self.update_history(row):
                    return
                self.check_motion()
                if self.duration_expired():
                    return
                self._poll_prediction()
                # 本 tick 固定选中的目标，映射后重查同一预测窗口。
                selected = self._select_action()
                if selected is None:
                    return
                prepared = self.prepare_command(selected.action, row)
                if prepared is None:
                    return
                command, anchor = prepared
                now = time.monotonic_ns()
                end = self.scheduler.window_end(now)
                if end is not None:
                    self._finish_expired_window(end)
                    return
                if self.scheduler.async_slot_elapsed(now):
                    return
                lease_end = now + COMMAND_LEASE_NS
                arm_expires_ns = min(selected.arm_expires_ns, lease_end)
                submission = self._submit_action(
                    command, expires_ns=min(selected.submit_by_ns, lease_end),
                    arm_expires_ns=arm_expires_ns,
                )
                if self.duration_expired():
                    return
                if anchor is not None:
                    self.ik_reference = IKReference(
                        cast(np.ndarray, command.arm_qpos), anchor, cast(int, submission.arm_published_ns),
                    )
                self.scheduler.commit(arm_expires_ns)
                if self.state == "RESUMING":
                    self.state = "RUNNING"
            except (HandTargetRejected, HandCommandUnconfirmed) as exc:
                self.stop(str(exc))
