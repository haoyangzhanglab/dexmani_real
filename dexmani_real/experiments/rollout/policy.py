"""单轮策略运行。观测历史和预测窗口仅在该轮有效。"""

import logging
import time
from collections import deque
from dataclasses import asdict
from typing import TYPE_CHECKING, Literal, cast

from dexmani_real.actions import ActionRejected, ActionRequest, correct_model_step, decode_action
from dexmani_real.experiments.episode import EndReason, Episode
from dexmani_real.experiments.rollout import dagger
from dexmani_real.experiments.rollout.results import RolloutResult, utc_now
from dexmani_real.geometry.pose import DegenerateRotationError
from dexmani_real.kinematics import IKReferenceError
from dexmani_real.kinematics.robot_model import HandTargetRejected, PositionLimitError, arm_reference_from_feedback
from dexmani_real.observations import snapshot as obs
from dexmani_real.policies.action_chunking import ActionChunkScheduler, PredictionRequest, SelectedAction, WindowEnd
from dexmani_real.retargeting.wrist import StartPoseRejected
from dexmani_real.robots import commands
from dexmani_real.robots.xhand.feedback import tactile_calibration_flags
from dexmani_real.teleoperators.vr.recovery import VRRecovery
from dexmani_real.teleoperators.vr.tracking import VRFollower
from dexmani_real.utils.log import error_detail
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S, SERVICE_POLL_S

if TYPE_CHECKING:
    from dexmani_real.kinematics.differential_ik import IKReference

logger = logging.getLogger(__name__)

# 到租期中点就续发制动，留出调度和回执余量。
ARM_HOLD_REFRESH_NS = commands.COMMAND_LEASE_NS // 2


class PolicyRollout(Episode):
    """每轮独占策略时钟、观测历史、预测窗口和已提交的 IK 参考。"""

    observation_timeout_reason = "failed"

    def __init__(self, session, *, index: int, epoch: int):
        super().__init__(session, epoch)
        self.model, self.inputs = session.model, session.inputs
        self.result = RolloutResult(index)
        info = self.inputs.info
        self.scheduler = ActionChunkScheduler(
            self.runtime.execution,
            info.future_steps,
            targets=self.targets,
            submission_budget_ns=self.runtime.hand.submission_budget_ns,
        )
        # 设备快照有独立的只读载荷，历史窗口只持有引用，组帧交给模型线程。
        self.history: deque[obs.Observation] = deque(maxlen=info.n_obs_steps)
        self.vr = None
        if self.teleoperator is not None:
            self.recovery = VRRecovery(self.robot, self.teleoperator)
            self.vr = VRFollower(self.teleoperator, self.channels)
        self.collection_source = session.recording_source or "policy_rollout"
        self.ik_reference: IKReference | None = None
        self.phase: dagger.ControlPhase = "RUNNING"
        self.next_arm_hold_ns: int  # 首次保持发布后，按实际发布时间续租。
        self.hand_hold_ns: int | None = None
        self.input_deadline_ns: int  # 只在 input_issue 非空时生效，原因改变不续期。
        self.input_issue: str | None = None
        self.interrupted_request: PredictionRequest | None = None
        self.stall_ns = round(self.runtime.execution.policy_stall_timeout_s * 1e9)
        self.waiting_since_ns: int | None = None

    def run_control(self):
        try:
            self.prepare()
            while not self.finished:
                timeout = min(SERVICE_POLL_S, max(0, self.scheduler.next_step_ns - time.monotonic_ns()) / 1e9)
                if self._service_control(timeout):
                    self.run_control_tick()
        except commands.OperationCancelled as exc:
            # 取消不能掩盖同时发生的设备或 worker 故障。
            self.robot.check_health()
            self.session.poll_operator()
            preparing = self.scheduler.started_ns is None
            if (
                preparing
                and self.motion.operation_current(self.epoch)
                and not isinstance(exc, commands.FeedbackUnavailable)
            ):
                raise
            self.stop(str(exc))

    def prepare(self):
        session, inputs = self.session, self.inputs
        self._poll_preparation()
        self.robot.stop(mode="standby")
        self.motion.hand_safety.require_ready()
        # 待命时可重新校零，每轮按当前状态记录，两个触觉通道共用一次校准。
        if session.tactile_channels:
            flags = tactile_calibration_flags(self.robot.hand.tactile_metadata)
            self.result.tactile_calibration = flags
            for name in inputs.spec.tactile_fields:
                expected = inputs.info.data_processing[name]
                if not flags.items() <= expected.items():
                    logger.warning("请核对触觉校准条件，训练数据=%s，本轮=%s", expected, flags)
                    break
        if inputs.spec.hoi:
            assert self.channels is not None
            self.channels.request_hoi(active=True)
        timeout_s = self.runtime.execution.hoi_start_timeout_s if inputs.spec.hoi else INITIAL_STATE_TIMEOUT_S
        row = self.wait_for_observation(timeout_s=timeout_s)
        if row is None:
            return
        self.model.prepare_episode(
            inputs, row, service=lambda: self._poll_preparation("policy preparation cancelled", service_feedback=True)
        )
        if session.recording_source:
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
            raise commands.OperationCancelled("final admission declined")
        self.scheduler.started_ns = started_ns
        self.result.started_utc = utc_now()
        logger.info("第 %03d 轮开始，等待首个预测。", self.result.index)

    def run_control_tick(self) -> None:
        """在同一个时钟上执行人工示范或策略。只有完整提交才能更新控制参考。"""
        if self._check_policy_stall():
            return
        self.collect_model_task()
        if self.finished or self.target_expired() or self._input_expired():
            return

        holding = self.phase not in ("RUNNING", "EXPERT")
        if holding:
            self.refresh_hold()
        clock = self.scheduler
        skipped = clock.advance(time.monotonic_ns())
        due = skipped is not None
        if due and self.open_tick(clock.current_step_ns, self.phase, slot=clock.last_slot):
            # 断段清空预测和锚定窗口，仍须从上次真实提交的关节目标继续限速。
            self.history.clear()
            self.scheduler.clear()
            if self.vr is not None:
                self.recovery.window.reset()

        try:
            if self.phase in dagger.HUMAN_PHASES:
                dagger.run_expert_tick(self, due=due)
                return
            if skipped is None:
                if not self._pause_if_interrupted() and self.phase in dagger.RETURN_PHASES:
                    dagger.observe_return(self)
                return
            if holding and self.robot.arm_hold_pending:
                self.skip("arm_hold_pending")
                return
            previous = self.targets.last
            self.step_policy(skipped)
        except (StartPoseRejected, IKReferenceError, HandTargetRejected) as exc:
            self.stop(str(exc))
            return
        if self.finished or self.motion.stop_signal.is_set() or self.duration_expired():
            return
        # 包括断段后仍在等旧任务的情况。末槽未提交时必须趁旧目标有效制动。
        next_submit = clock.next_step_ns + clock.submission_budget_ns
        if self.phase == "RUNNING" and self.targets.last is previous and self.targets.expired(next_submit):
            self._finish_window()

    def step_policy(self, skipped: int) -> None:
        """一拍只提交一个预测动作。等待与交接都可能使本拍失效。"""
        if self.waiting_since_ns is None and self.phase != "RETURN_PENDING" and self.input_issue is None:
            self.waiting_since_ns = time.monotonic_ns()
        elapsed_ns = skipped * self.scheduler.dt_ns
        if self.phase == "RUNNING" and self.targets.last is not None and elapsed_ns >= self.scheduler.max_age_ns:
            self._finish_window("prediction_expired")
            return
        row = self.get_observation()
        if row is None:
            return
        try:
            selected = self.select_action(row)
            if selected is None:
                return
            command, step = decode_action(
                selected.action,
                self.robot,
                solver=self.session.solver,
                measured=row.arm["qpos"][0],
                reference=self.ik_reference,
            )
            submission = self.send_policy_action(row, command, selected)
        except (DegenerateRotationError, ActionRejected) as exc:
            self.stop(f"action_rejected: {exc}")
            return
        except (PositionLimitError, commands.HandCommandUnconfirmed) as exc:
            self.stop(str(exc))
            return

        # 预算不足、交接或反馈中断都可能在解码后取消提交。此时不能消耗预测或更新 IK。
        if submission is None:
            return
        self.waiting_since_ns = None
        self.result.policy_submissions += 1
        self.scheduler.commit()
        self.set_phase("RUNNING")
        if step is not None:
            self.ik_reference = step.commit(submission)

    def get_observation(self) -> obs.Observation | None:
        """异步投影期间仍可停止或接管，过期的观测不能进入下一次预测。"""
        request = self.model.request
        waiting = None
        if self.phase != "RUNNING" and self.hand_hold_ns is None:
            waiting = "hand_hold_pending"
        elif request is not None and request is not self.scheduler.pending:
            waiting = "discard_pending"
        if (
            self.session.record_rgbd
            and "camera" not in self.inputs.spec.streams
            and (issue := self.recording_camera_issue(self.tick))
        ):
            self.truncate_recording(issue)
            return None
        phase = self.phase
        row = self.inputs.get_observation(
            self.channels,
            self.robot,
            self.streams,
            tick=self.tick,
            payload=waiting is None,
            deadline_ns=self.tick_deadline() - self.scheduler.submission_budget_ns,
            service=lambda: self._service_control(0) and self.phase == phase and not self._pause_if_interrupted(),
        )
        if self.finished or self.phase != phase or row.missing == "scene_interrupted":
            self.skip(row.missing or "control_changed")
            return None
        if not self._model_input_valid(row) or self._check_policy_stall() or self.phase != phase:
            return None
        if waiting:
            self.skip(waiting)
            return None
        # 点云计算期间到达的异步预测仍可交接到本拍。
        self.collect_model_task()
        if self.finished or self.phase != phase:
            return None
        if self.phase in dagger.RETURN_PHASES and dagger.observe_return(self, row) is None:
            self.skip("return_pending")
            return None
        return row

    def select_action(self, row: obs.Observation) -> SelectedAction | None:
        """接纳观测，选取本拍动作并按需预取下一段预测。"""
        self.history.append(row)
        self.check_motion()
        if self.duration_expired():
            return None
        scheduler = self.scheduler
        assert row.aligned is not None
        decision = scheduler.select(time.monotonic_ns(), source_ns=row.aligned.source_ns)
        if request := decision.request:
            self.model.predict(self.inputs, tuple(self.history), request)
        # 拍内等待可能转交控制权。只接纳仍属当前请求的结果。
        pending = scheduler.pending
        wait_sync = scheduler.mode == "sync" and decision.window_end is None
        if wait_sync and pending is not None and self.collect_model_task(self._service_sync_wait) is pending:
            decision = scheduler.select_ready(time.monotonic_ns())
        if self.finished or self.phase in dagger.HUMAN_PHASES:
            return None
        if decision.window_end is not None:
            self._finish_window(decision.window_end)
            return None
        selected = decision.selected
        if selected is None:
            self.skip("prediction_pending")
            return None
        # 本拍已无联合提交余量时跳过解码和 IK。
        if not self.robot.hand.submission_fits(self.tick_deadline(selected.prediction_by_ns)):
            self.skip("insufficient_budget")
            return None
        return selected

    def send_policy_action(
        self, row: obs.Observation, command: commands.RobotCommand, selected: SelectedAction
    ) -> commands.CommandSubmission | None:
        """交还时在 IK 后再读一次停稳反馈。所有阻塞计算结束后复核本拍来源和时限。"""
        submit_by = self.tick_deadline(selected.prediction_by_ns)
        latest = submit_by - self.scheduler.submission_budget_ns
        # 推理延迟可能压缩下一步的实际间隔。只等待本拍内可满足的最短时间，禁止追发。
        due = self.robot.earliest_submission_ns(command)
        while (now := time.monotonic_ns()) < due < latest:
            if not self._service_policy_wait(timeout=min(SERVICE_POLL_S, (due - now) / 1e9)):
                return None
        initial = None
        if self.phase == "RETURNING" and (initial := dagger.observe_return(self)) is None:
            return None
        if self.control_changed():
            return None
        self.check_motion()
        if self.duration_expired() or not self._model_input_valid(row, before_submission=True):
            return None
        now = time.monotonic_ns()
        if end := self.scheduler.window_end(now):
            self._finish_window(end)
            return None
        if max(now, due) >= latest:
            self.skip("insufficient_budget")
            return None

        # 首步或保持后恢复没有连续提交可参考，限速从新鲜实测起算。
        if self.targets.last_joint_submission is None:
            if initial is None:
                initial = self.robot.read_state()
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
                self.control_changed()
                or self.duration_expired()
                or not self._model_input_valid(row, before_submission=True)
            ):
                return None
        if self._check_policy_stall() or self.phase in dagger.HUMAN_PHASES:
            return None
        try:
            return self.submit_target(
                command,
                request=ActionRequest(
                    "policy", selected.action, request_slot=selected.request.slot, action_index=selected.action_index
                ),
                stream_from=row,
                arm_expires_ns=min(now + commands.COMMAND_LEASE_NS, selected.arm_expires_ns),
                submit_by_ns=submit_by,
                initial_state=initial,
            )
        except commands.HandFeedbackGap:
            self.skip("hand_feedback")
            self.begin_hold()
            return None

    def collect_model_task(self, service=None) -> PredictionRequest | None:
        """回收已完成的任务，只有当前调度器接纳的预测才返回请求。"""
        request = self.model.request
        if service is None and request is not None:
            # 非阻塞回收只取已观察到结束的任务，防止跨过上一轮检查后才超时。
            if self.model.prediction_finished_ns is None:
                return None
            self._check_policy_stall()
        try:
            actions = self.model.collect(service)
        except Exception as exc:
            # 只隔离接管时明确作废的任务。服务回调异常时任务仍在途。
            if request is None or request is not self.interrupted_request or not self.model.idle:
                raise
            self.result.discarded_prediction_error = error_detail("discarded_prediction", exc)
            logger.exception("已作废的推理失败，人工纠正仍有效。策略已停用，按 S 保存并退出。")
            if not self.finished:
                self.event("discarded_prediction_error")
                if self.phase in dagger.RETURN_PHASES:
                    self.begin_hold("EXPERT_PAUSED")
            return None
        if request is None or actions is None:
            return None
        self.interrupted_request = None
        if self.result.prediction_stall is not None:
            return None
        accepted = self.scheduler.resolve(request, actions)
        return None if self.finished else accepted

    def _finish_window(self, skip_reason: WindowEnd | None = None) -> None:
        """窗口失效时回收预测。拍末因租期不足而制动时，保留本拍已有的跳过原因。"""
        if skip_reason is not None:
            self.skip(skip_reason)
        self.collect_model_task()
        if self.finished or self.target_expired():
            return
        if skip_reason == "handoff_missed" and self.scheduler.adopt_at_time(time.monotonic_ns()):
            return
        self.begin_hold()

    def _model_input_valid(self, row, *, before_submission: bool = False) -> bool:
        """设备过期立即停止。模型输入暂缺时制动，恢复后只允许新预测。"""
        row.require_feedback(self.runtime.arm, self.runtime.hand)
        if issue := row.alignment_issue():
            self.skip(issue)
            self._wait_input(issue)
            return False
        if self._pause_if_interrupted(check_tracking=before_submission):
            self.skip(self.input_issue or "hand_feedback")
            return False
        if self.input_issue is not None:
            if self._input_expired():
                return False
            self.event("input_recovered")
            self.input_issue = None
        return True

    def _wait_input(self, issue: str) -> None:
        if self.input_issue is None:
            self.mark_gap()
            self.input_deadline_ns = time.monotonic_ns() + int(INITIAL_STATE_TIMEOUT_S * 1e9)
        if issue != self.input_issue:
            self.event(issue)
            self.input_issue = issue
        self.begin_hold()

    def _input_expired(self) -> bool:
        if self.input_issue is not None and time.monotonic_ns() >= self.input_deadline_ns:
            self.stop(f"model_input_timeout: {self.input_issue}")
            return True
        return False

    def _pause_if_interrupted(self, *, check_tracking: bool = True) -> bool:
        """首条预测也不能跨过反馈中断。提交前和拍间还要复查最新的物体跟踪。"""
        since = self.scheduler.started_ns if self.targets.last is None else self.hand_hold_ns
        if self.hand_interrupted(since):
            self.begin_hold()
            return True
        if check_tracking and self.inputs.tracking_unavailable(self.channels):
            self._wait_input("hoi_unavailable")
            return True
        return False

    def _clear_policy_context(self) -> None:
        self.history.clear()
        self.scheduler.clear()
        self.ik_reference = None

    def set_phase(self, phase: dagger.ControlPhase) -> None:
        if phase != self.phase:
            self.event(phase)
            self.phase = phase

    def begin_hold(
        self, phase: Literal["RESUMING", "TAKEOVER_PENDING", "EXPERT_PAUSED", "RETURN_PENDING"] = "RESUMING"
    ) -> None:
        """切换阶段时断段，离开实际控制时才发布保持。再次中断丢弃尚未执行的预测。"""
        if self.target_expired():
            return
        previous = self.phase
        # 交还期间失去反馈要重新累计停稳，其余策略中断等待新观测。
        if phase == "RESUMING" and previous in dagger.RETURN_PHASES:
            phase = "RETURN_PENDING"
        # 跳拍可能先清掉历史，在途的预测仍须按控制权作废。
        self._clear_policy_context()
        if previous != phase:
            self.mark_gap()
        self.set_phase(phase)
        if previous in ("RUNNING", "EXPERT"):
            self.refresh_hold(start=True)
        elif self.vr is not None and phase not in ("RESUMING", previous):
            self.recovery.reset(self.hand_hold_ns)
        if phase == "EXPERT_PAUSED":
            self.recovery.requested_ns = None
            logger.warning("人工跟随已暂停。保持手形稳定后按 V 重新接管，按 S 结束本轮。")

    def refresh_hold(self, *, start=False):
        previous = self.hand_hold_ns
        hand_deadline_ns = self.targets.expires_ns
        if start or (time.monotonic_ns() >= self.next_arm_hold_ns and not self.robot.arm_hold_pending):
            self.check_motion()
            state = self.robot.read_state()
            now = time.monotonic_ns()
            if not state.arm_fresh(self.runtime.arm, now):
                raise commands.FeedbackUnavailable("device feedback: arm_feedback_stale")
            submission = self.submit_target(commands.ARM_HOLD, arm_expires_ns=now + commands.COMMAND_LEASE_NS)
            assert submission is not None
            hand_deadline_ns = submission.submit_by_ns
            self.next_arm_hold_ns = cast(int, submission.arm_published_ns) + ARM_HOLD_REFRESH_NS
        if start:
            self.hand_hold_ns = None
        elif previous is not None and self.hand_interrupted(previous):
            self.mark_gap()
            # 同一次轮询就可能重新确认保持，旧预测不能跨过反馈中断。
            self._clear_policy_context()
            self.hand_hold_ns = None
        if self.hand_hold_ns is None:
            self.hand_hold_ns = self.hold_hand(deadline_ns=hand_deadline_ns, check_abort=self.check_motion)

        if self.vr is not None and (start or previous != self.hand_hold_ns):
            self.recovery.reset(self.hand_hold_ns)

    def control_changed(self) -> bool:
        """V 由主线程处理。求解期间若收到了切换请求，本拍的旧动作就作废。"""
        if self.vr is None:
            return False
        phase = self.phase
        self.session.poll_operator()
        return self.finished or self.phase != phase

    def _service_control(self, timeout: float) -> bool:
        """控制拍之间和拍内等待共用同一组停止条件。"""
        self.session.poll_operator(timeout=timeout)
        self.robot.service_feedback()
        if self.finished:
            return False
        self.check_motion()
        self.check_recording()
        return not (self.duration_expired() or self._input_expired() or self._check_policy_stall())

    def _service_policy_wait(self, *, timeout: float = 0) -> bool:
        """拍内等待时仍处理停止、接管和设备异常，控制权变化即放弃原动作。"""
        return self._service_control(timeout) and self.scheduler.active and not self._pause_if_interrupted()

    def _service_sync_wait(self) -> bool:
        if not self._service_policy_wait():
            return False
        pending = self.scheduler.pending
        assert pending is not None
        deadline = self.tick_deadline(pending.first_by_ns)
        return self.robot.hand.submission_fits(deadline)

    def _check_policy_stall(self) -> bool:
        """清空调度器不会取消线程。人工控制不消耗策略等待预算，在途计算仍有截止。"""
        if self.finished or self.result.prediction_stall is not None:
            return self.finished
        now = time.monotonic_ns()
        started = self.model.prediction_started_ns
        finished = self.model.prediction_finished_ns
        if started is not None and (finished or now) - started >= self.stall_ns:
            reason = "prediction_timeout"
        elif (
            self.input_issue is None
            and self.waiting_since_ns is not None
            and now - self.waiting_since_ns >= self.stall_ns
        ):
            reason = "policy_no_progress"
        else:
            return False
        self.result.prediction_stall = {
            "reason": reason,
            "timestamp_ns": now,
            "prediction_started_ns": started,
            "prediction_finished_ns": finished,
            "waiting_since_ns": self.waiting_since_ns,
        }
        self.interrupted_request = self.model.request
        self.event(reason)
        if self.phase in (*dagger.HUMAN_PHASES, *dagger.RETURN_PHASES):
            logger.error("策略已停用，人工纠正仍可保存。%s", reason)
            if self.phase in dagger.RETURN_PHASES:
                self.begin_hold("EXPERT_PAUSED")
            return False
        self.stop(reason, reason="failed")
        return True

    def check_motion(self):
        if not self.motion.streaming_allowed(self.epoch):
            self.robot.check_motion_allowed()
            raise commands.OperationCancelled("operation cancelled")

    def _poll_preparation(self, reason="cancelled before preparation", *, service_feedback=False):
        self.session.poll_operator()
        if service_feedback:
            self.robot.service_feedback()
        self.motion.hand_safety.require_ready()
        if not self.motion.operation_current(self.epoch):
            raise commands.OperationCancelled(reason)

    def initial_observation(self, after_ns):
        self._poll_preparation("initial observation cancelled")
        row = self.inputs.get_observation(
            self.channels,
            self.robot,
            self.streams,
            payload=not self.model.warmed_up,
            service=lambda: self._poll_preparation(service_feedback=True),
        )
        self.robot.service_feedback(row)
        if self.session.record_rgbd and (issue := self.recording_camera_issue()):
            return row, issue
        if issue := row.feedback_issue(self.runtime.arm, self.runtime.hand) or row.alignment_issue():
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

    def recording_camera_issue(self, tick=None):
        assert self.channels is not None
        return obs.camera_issue(self.channels.camera_timing(tick), self.runtime.camera, now_ns=time.monotonic_ns())

    def truncate_recording(self, issue: str) -> None:
        assert self.recorder is not None
        self.recorder.truncate(issue)
        self.stop(issue)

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
        if self.inputs.spec.hoi:
            assert self.channels is not None
            self.channels.request_hoi(active=False)

    def fail(self, stage: str, error: BaseException) -> None:
        preparing = self.scheduler.started_ns is None
        super().fail("preparation" if preparing and stage == "control" else stage, error)
        # 迟到的错误升级结果，保留首次停止的时间和操作原因。
        self.reason = "preparation_failed" if preparing else "failed"

    def report(self) -> None:
        """写盘和在途推理都收尾后，补齐已登记的试次结果。"""
        self.result.hand_hold = self.hand_hold
        self.result.warning_summary = asdict(self.warning_summary) if self.warning_summary is not None else None
        self.result.termination_reason = self.reason
        self.result.termination_details = self.termination_details
        self.result.discard_requested = self.save_recording is False
        if self.recorder is not None:
            self.result.raw = self.recorder.result()
        self.result.record_failures(self.submission_failures)
        self.result.errors = [error_detail(stage, exc) for stage, exc in self.errors]
        self.result.log()
