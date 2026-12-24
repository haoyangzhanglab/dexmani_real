"""示教和策略共享试次时钟、设备租期、控制权切换与录制。"""

from __future__ import annotations

import logging
import time
from collections import deque
from functools import partial
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from dexmani_real.actions import ActionRequest
from dexmani_real.datasets.raw.recorder import EpisodeRecorder
from dexmani_real.experiments.rollout import dagger, policy
from dexmani_real.experiments.rollout.results import RolloutResult, utc_now
from dexmani_real.kinematics import IKReferenceError
from dexmani_real.kinematics.robot_model import HandTargetRejected, PositionLimitError, arm_reference_from_feedback
from dexmani_real.observations import snapshot as obs
from dexmani_real.policies.action_chunking import ActionChunkScheduler, ControlClock, PredictionRequest
from dexmani_real.retargeting.wrist import StartPoseRejected
from dexmani_real.robots import commands
from dexmani_real.robots.xhand.feedback import tactile_calibration_flags
from dexmani_real.teleoperators.vr.tracking import VRFollower, VRRecovery
from dexmani_real.utils.log import error_detail
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S, SERVICE_POLL_S, tick_gap

if TYPE_CHECKING:
    from dexmani_real.kinematics.differential_ik import IKReference

logger = logging.getLogger(__name__)
EndReason = Literal["cancelled", "operator", "quit", "estop", "failed", "duration_complete"]


class Trial:
    def __init__(self, session, epoch: int, index=1):
        self.session = session
        self.robot, self.runtime, self.motion = session.robot, session.runtime, session.motion
        self.teleoperator = session.teleoperator
        self.epoch = epoch
        self.recorder: EpisodeRecorder | None = None
        self.save_recording: bool | None = None
        self.errors: list[tuple[str, BaseException]] = []
        self.submission_failures: list[dict] = []
        self.reason: str | None = None
        self.termination_details: str | None = None
        self.deadline_ns: int | None = None
        self.targets = self.robot.targets
        self.channels = session.sensors.channels if session.sensors else None
        self.streams = obs.sample_streams(self.robot, self.channels)
        self.hand_hold = None
        self.tick: np.ndarray | None = None
        self.gap_pending = False
        self.model, self.inputs = session.model, session.inputs
        self.demo = session.demo
        if (self.demo and self.teleoperator is None) or (not self.demo and (self.inputs is None or self.model is None)):
            raise RuntimeError("trial requires a prepared controller")
        self.vr = None
        if self.teleoperator is not None:
            self.recovery = VRRecovery(self.robot, self.teleoperator)
            self.vr = VRFollower(self.teleoperator, self.channels)
        if self.demo:
            self.clock = ControlClock(self.teleoperator.period_ns)
        else:
            info = self.inputs.info
            self.history: deque[obs.Observation] = deque(maxlen=info.n_obs_steps)
            self.clock = self.scheduler = ActionChunkScheduler(
                self.runtime.execution,
                info.future_steps,
                targets=self.targets,
                submission_budget_ns=self.runtime.hand.submission_budget_ns,
            )
            self.result = RolloutResult(index)
            hand = self.robot.hand
            self._warning_start = hand.io.warnings.latest_sequence if hand is not None else 0
            self.ik_reference: IKReference | None = None
            self.input_deadline_ns: int  # 缺失原因改变不续期。
            self.input_issue: str | None = None
            self.interrupted_request: PredictionRequest | None = None
            self.stall_ns = round(self.runtime.execution.policy_stall_timeout_s * 1e9)
            self.waiting_since_ns: int | None = None

        self.phase: dagger.ControlPhase = "EXPERT" if self.demo else "RUNNING"
        self.next_arm_hold_ns = 0  # 准备时已离合，首拍即发布保持。
        self.hand_hold_ns: int | None = None

    @property
    def finished(self) -> bool:
        return self.reason is not None

    def run(self) -> None:
        """准备和控制共用一次停机。清理故障单独记录，不能覆盖主异常。"""
        try:
            self.run_control()
        except BaseException as exc:
            self.fail("control", exc)
            raise
        finally:
            self._stop_control()
        if self.errors:
            stage, error = self.errors[0]
            self.fail(stage, error)
            raise error

    def run_control(self):
        try:
            self.prepare()
            while not self.finished:
                timeout = min(SERVICE_POLL_S, max(0, self.clock.next_step_ns - time.monotonic_ns()) / 1e9)
                if self._service_control(timeout):
                    self.run_control_tick()
        except commands.OperationCancelled as exc:
            # 取消不能掩盖同时发生的设备或 worker 故障。
            self.robot.check_health()
            self.session.poll_operator()
            preparing = self.clock.started_ns is None
            if (
                preparing
                and self.motion.operation_current(self.epoch)
                and not isinstance(exc, commands.FeedbackUnavailable)
            ):
                raise
            self.stop(str(exc))

    def prepare(self):
        self._poll_preparation()
        self.robot.stop(mode="standby")
        self.motion.hand_safety.require_ready()
        if self.demo:
            if self.wait_for_observation() is None:
                return
        elif not self.prepare_policy():
            return
        self.clock.started_ns = self.begin_control()
        if self.clock.started_ns is None:
            if self.demo:
                self.stop("begin_unavailable")
            elif not self.finished:
                raise commands.OperationCancelled("final admission declined")
        elif not self.demo:
            self.result.started_utc = utc_now()
            logger.info("第 %03d 轮开始，等待首个预测。", self.result.index)

    def prepare_policy(self) -> bool:
        session, inputs = self.session, self.inputs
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
            return False
        self.model.prepare_episode(
            inputs, row, service=lambda: self._poll_preparation("policy preparation cancelled", service_feedback=True)
        )
        if session.record:
            self._poll_preparation("cancelled before recorder start")
        return True

    def _poll_preparation(self, reason="cancelled before preparation", *, service_feedback=False):
        self.session.poll_operator()
        if service_feedback:
            self.robot.service_feedback()
        self.motion.hand_safety.require_ready()
        if self.demo and (self.vr is None or not self.vr.connected):
            raise commands.FeedbackUnavailable("vr_disconnected")
        if not self.motion.operation_current(self.epoch):
            raise commands.OperationCancelled(reason)

    def wait_for_observation(self, *, after_ns=None, timeout_s=INITIAL_STATE_TIMEOUT_S):
        """采样也计入准备时限。取消立即返回，缺失或过期的来源等下一帧。"""
        deadline_ns = time.monotonic_ns() + int(timeout_s * 1e9)
        while (sample := self.initial_observation(after_ns)) is not None:
            row, issue = sample
            if time.monotonic_ns() >= deadline_ns:
                detail = issue or "initial_observation_timeout"
                self.stop(detail, reason="cancelled" if self.demo else "failed")
                logger.warning("本轮未开始：%s；等待停止与收尾。", detail)
                return None
            if issue is None:
                return row
            time.sleep(SERVICE_POLL_S)
        return None

    def initial_observation(self, after_ns):
        self._poll_preparation("initial observation cancelled")
        if self.demo:
            row = obs.read_vr_observation(self.channels, self.robot)
        else:
            row = self.inputs.get_observation(
                self.channels,
                self.robot,
                self.streams,
                payload=not self.model.warmed_up,
                service=lambda: self._poll_preparation(service_feedback=True),
            )
        self.robot.service_feedback(row)
        camera_issue = self.recording_camera_issue()
        now = time.monotonic_ns()
        feedback = row.feedback_issue(self.runtime.arm, self.runtime.hand, now_ns=now)
        if self.demo:
            assert self.vr is not None
            issue = feedback or camera_issue or self.vr.packet_issue(row, now)
        else:
            issue = feedback or row.alignment_issue()
            issue = camera_issue or (f"model_input_{issue}" if issue else None)
        issue = issue or obs.initial_joint_issue(row, self.robot, after_ns)
        if issue or self.demo:
            return row, issue
        try:
            arm_reference_from_feedback(row.arm["qpos"][0], self.robot.arm_lower, self.robot.arm_upper)
        except PositionLimitError as exc:
            self.stop(str(exc), reason="failed")
            logger.warning("本轮未开始：%s；停稳后请检查起始姿态。", exc)
            return None
        return row, None

    def begin_control(self) -> int | None:
        """先开启可选录制，再切换设备。每个阻塞阶段之后都等新鲜反馈，最后才启动试次时钟。"""
        session = self.session
        if session.recording_dir is not None:
            control_hz = self.runtime.teleop.control_hz if self.demo else self.runtime.execution.control_hz
            # 先交给本轮持有，启动被中断时仍能收尾。
            self.recorder = EpisodeRecorder(session.recording_dir, control_hz=control_hz)
            self.recorder.start(
                streams=self.streams,
                task_label=session.task_name if self.demo else self.inputs.info.task_name,
                collection_source=session.source,
                episode_index=None if self.demo else self.result.index,
                camera_snapshot=session.camera_snapshot if session.record_rgbd else None,
                hand=self.robot.hand,
                effective_parameters=session.effective_parameters,
            )
            if self.wait_for_observation(after_ns=time.monotonic_ns()) is None:
                return None

        # prepare_streaming 在切换前及等待期间均检查按键与设备。
        self.robot.prepare_streaming(
            self.epoch,
            period_ns=self.clock.dt_ns,
            poll_operator=self._poll_preparation if self.demo else session.poll_operator,
        )
        if self.wait_for_observation() is None:
            return None
        with self.motion.lock:
            if not self.motion.streaming_allowed(self.epoch):
                return None
            started_ns = time.monotonic_ns()
        if session.max_duration_s is not None:
            self.deadline_ns = started_ns + int(session.max_duration_s * 1e9)
        return started_ns

    def _service_control(self, timeout: float) -> bool:
        self.session.poll_operator(timeout=timeout)
        self.robot.service_feedback()
        if self.finished:
            return False
        self.check_motion()
        self.check_recording()
        if self.duration_expired():
            return False
        return self.demo or not (policy.input_expired(self) or policy.stalled(self))

    def run_control_tick(self) -> None:
        """在同一个时钟上执行人工示范或策略。只有完整提交才能更新控制参考。"""
        if not self.demo:
            policy.collect_prediction(self)
            if self.finished or policy.input_expired(self):
                return
        if self.target_expired():
            return

        holding = self.phase not in ("RUNNING", "EXPERT")
        if holding:
            self.refresh_hold()
        clock = self.clock
        skipped = clock.advance(time.monotonic_ns())
        due = skipped is not None
        phase = ("PAUSED" if holding else "TELEOP") if self.demo else self.phase
        if due and self.open_tick(phase):
            # 跳拍清空预测，仍从真实提交目标继续限速。
            self._clear_policy_context(keep_ik=True)
            if self.vr is not None:
                self.recovery.window.reset()

        try:
            if self.phase in dagger.HUMAN_PHASES:
                dagger.run_expert_tick(self, due=due)
                return
            if skipped is None:
                if not policy.pause_if_interrupted(self) and self.phase in dagger.RETURN_PHASES:
                    dagger.observe_return(self)
                return
            if holding and self.robot.arm_hold_pending:
                self.skip("arm_hold_pending")
                return
            previous = self.targets.last
            policy.run_policy_tick(self, skipped)
        except (StartPoseRejected, IKReferenceError, HandTargetRejected) as exc:
            self.stop(str(exc))
            return
        if self.finished or self.motion.stop_signal.is_set() or self.duration_expired():
            return
        # 包括断段后仍在等旧任务的情况。末槽未提交时必须趁旧目标有效制动。
        next_submit = clock.next_step_ns + self.scheduler.submission_budget_ns
        if self.phase == "RUNNING" and self.targets.last is previous and self.targets.expired(next_submit):
            policy.finish_window(self)

    def open_tick(self, phase) -> bool:
        """本拍开始时合并显式中断、跳槽和实际采样间隔。Raw 与策略共用这一处断段。"""
        planned_ns = self.clock.current_step_ns
        previous = self.tick
        tick = obs.capture_tick(self.streams, planned_ns, phase)
        dt = self.targets.period_ns
        if previous is not None:
            tick["camera_floor"] = previous["camera_floor"]
            elapsed = planned_ns - int(previous["planned_ns"])
            if tick_gap(elapsed, int(tick["control_ns"]) - int(previous["control_ns"]), dt):
                self.mark_gap()
        broken = self.gap_pending
        if broken:
            tick["camera_floor"] = max(
                int(tick["camera_sequence"]), int(previous["camera_sequence"]) + 1 if previous is not None else 0
            )
            self.gap_pending = False
        tick["slot"] = self.clock.last_slot
        tick["generation"] = (int(previous["generation"]) if previous is not None else 0) + int(broken)
        self.tick = tick
        if self.recorder is not None:
            # 保留本拍引用，求解或下发期间仍可能补记跳过原因。
            self.recorder.ticks.append(tick)
        return broken

    def tick_deadline(self, extra_ns: int | None = None) -> int:
        assert self.tick is not None
        deadline = int(self.tick["planned_ns"]) + self.targets.period_ns
        if self.deadline_ns is not None:
            deadline = min(deadline, self.deadline_ns)
        if extra_ns is not None:
            deadline = min(deadline, extra_ns)
        return self.targets.limit(deadline)

    def target_expired(self) -> bool:
        if not self.targets.expired(time.monotonic_ns()):
            return False
        self.stop("target_expired")
        return True

    def duration_expired(self) -> bool:
        if self.deadline_ns is None or self.finished:
            return False
        if time.monotonic_ns() < self.deadline_ns:
            return False
        self.stop("max_record_duration" if self.demo else "duration_timeout", reason="duration_complete")
        return True

    def check_motion(self):
        if self.demo and (self.vr is None or not self.vr.connected):
            raise commands.FeedbackUnavailable("vr_disconnected")
        if not self.motion.streaming_allowed(self.epoch):
            self.robot.check_motion_allowed()
            raise commands.OperationCancelled("operation cancelled")

    def hand_interrupted(self, since_ns: int | None) -> bool:
        """跟踪看上次提交使用的反馈，其他阶段看启动或保持确认时间。"""
        last = self.targets.last
        if last is not None and not last.command.arm_hold:
            since_ns = last.hand_feedback_timestamp_ns
        hand = self.robot.hand
        return hand is not None and hand.feedback_interrupted(since_ns)

    def check_recording(self) -> None:
        if self.recorder is not None:
            self.recorder.check_accepting()

    def recording_camera_issue(self):
        """录制同时依赖 RGB 和深度。控制开始后只查本拍冻结的帧组。"""
        if not self.session.record_rgbd:
            return None
        channels = self.channels
        assert channels is not None and channels.camera is not None
        camera = channels.camera
        seq = camera.latest_sequence if self.tick is None else int(self.tick["camera_sequence"])
        packet = camera.read_sequence(seq, fields=("timestamp_ns",)) if seq else None
        return obs.source_issue("camera_source", packet, self.runtime.camera.max_frame_age_s, time.monotonic_ns())

    def truncate_recording(self, issue: str) -> None:
        assert self.recorder is not None
        self.recorder.truncate(issue)
        self.stop(issue)

    def event(self, name, stamp_ns=None):
        if self.recorder is not None:
            self.recorder.add_event(name, stamp_ns)

    def mark_gap(self):
        if not self.gap_pending:
            self.event("gap")
            self.gap_pending = True

    def skip(self, reason: str) -> None:
        assert self.tick is not None
        self.tick["skip_reason"] = reason

    def submit_target(
        self,
        command: commands.RobotCommand,
        *,
        arm_expires_ns: int,
        stream_from: commands.RobotState | None = None,
        initial_state: commands.RobotState | None = None,
        request: ActionRequest | None = None,
        submit_by_ns: int | None = None,
    ) -> commands.CommandSubmission | None:
        recorder = self.recorder
        tick = recorder.tick_index if recorder else -1
        if command.arm_hold != (request is None):
            raise ValueError("only a hold may omit the action request")
        if not command.arm_hold:
            # 制动可在两拍之间发出。跟随目标只属于采样所在的控制拍。
            submit_by_ns = self.tick_deadline(submit_by_ns)
            budget = self.runtime.hand.submission_budget_ns if command.hand_qpos is not None else 0
            if time.monotonic_ns() + budget >= submit_by_ns:
                self.skip("insufficient_budget")
                return None

        def failed(event):
            event.update(source=request.source if request is not None else "hold", tick=tick)
            self.submission_failures.append(event)

        submission = self.robot.send_action(
            command,
            submit_by_ns=submit_by_ns,
            on_attempt=partial(recorder.add_command, request=request) if recorder else None,
            on_failure=failed,
            arm_expires_ns=arm_expires_ns,
            stream_from=stream_from,
            initial_state=initial_state,
        )
        if submission is None:
            self.skip("insufficient_budget")
        return submission

    def set_phase(self, phase: dagger.ControlPhase) -> None:
        if phase != self.phase:
            self.event(phase)
            self.phase = phase

    def control_changed(self) -> bool:
        """V 由主线程处理。求解期间若收到了切换请求，本拍的旧动作就作废。"""
        if self.vr is None:
            return False
        phase = self.phase
        self.session.poll_operator()
        return self.finished or self.phase != phase

    def _clear_policy_context(self, *, keep_ik=False) -> None:
        if self.demo:
            return
        self.history.clear()
        self.scheduler.clear()
        if not keep_ik:
            self.ik_reference = None

    def begin_hold(
        self, phase: Literal["RESUMING", "TAKEOVER_PENDING", "EXPERT_PAUSED", "RETURN_PENDING"] = "RESUMING"
    ):
        """准备时只切换阶段，控制开始后才检查本轮租期并发布保持。"""
        ready = self.clock.started_ns is not None
        if ready and self.target_expired():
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
        if self.demo and phase == "TAKEOVER_PENDING" and previous == "EXPERT":
            self.recovery.requested_ns = time.monotonic_ns()
        if ready and previous in ("RUNNING", "EXPERT"):
            self.refresh_hold(start=True)
        elif self.vr is not None and phase not in ("RESUMING", previous):
            self.recovery.reset(self.hand_hold_ns)
        if phase == "EXPERT_PAUSED":
            assert self.vr is not None
            self.vr.reset()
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
            lease = int(self.teleoperator.config.target_max_age_s * 1e9) if self.demo else commands.COMMAND_LEASE_NS
            submission = self.submit_target(commands.ARM_HOLD, arm_expires_ns=now + lease)
            assert submission is not None
            hand_deadline_ns = submission.submit_by_ns
            # 到租期中点就续发制动，留出调度和回执余量。
            self.next_arm_hold_ns = cast(int, submission.arm_published_ns) + lease // 2
        if start:
            self.hand_hold_ns = None
        elif previous is not None and self.hand_interrupted(previous):
            self.mark_gap()
            # 同一次轮询就可能重新确认保持，旧预测不能跨过反馈中断。
            self._clear_policy_context()
            self.hand_hold_ns = None
        if self.hand_hold_ns is None:
            if self.runtime.hand.enabled:
                self.hand_hold_ns = self.robot.hold_hand(deadline_ns=hand_deadline_ns, check_abort=self.check_motion)
                if self.hand_hold_ns is not None:
                    self.event("hand_hold", self.hand_hold_ns)
            else:
                self.hand_hold_ns = time.monotonic_ns()

        if self.vr is not None and (start or previous != self.hand_hold_ns):
            self.recovery.reset(self.hand_hold_ns)

    def stop(self, detail: str, *, reason: EndReason = "cancelled"):
        if self.finished:
            return
        ended_ns = time.monotonic_ns()
        self.motion.stop_signal.set()
        started_ns = self.clock.started_ns
        self.reason = reason
        if not self.demo:
            if started_ns is None:
                self.reason = "preparation_failed" if reason == "failed" else "start_cancelled"
            else:
                self.result.duration_s = (ended_ns - started_ns) / 1e9
        self.termination_details = detail
        self._clear_policy_context()
        if not self.demo and self.inputs.spec.hoi:
            assert self.channels is not None
            self.channels.request_hoi(active=False)

    def fail(self, stage: str, error: BaseException) -> None:
        preparing = self.clock.started_ns is None
        if preparing and stage == "control":
            stage = "preparation"
        self.motion.record_error(self.errors, stage, error)
        with self.motion.cleanup_stage(self.errors, "episode_stop"):
            self.stop(stage, reason="failed")
        # 迟到的错误升级结果，保留首次停止的时间和操作原因。
        self.reason = "preparation_failed" if preparing and not self.demo else "failed"

    def _stop_control(self) -> None:
        """停机回执也属于本轮。各项清理独立执行，不能因摘要失败而保留旧的遥操作基准。"""
        hand = self.robot.hand
        previous_hold = hand.last_hold if hand is not None else None
        with self.motion.cleanup_stage(self.errors, "stop"):
            self.robot.stop(mode="standby")
        if self.recorder is not None:
            with self.motion.cleanup_stage(self.errors, "recording_seal"):
                self.recorder.seal()
        if hand is not None:
            with self.motion.cleanup_stage(self.errors, "hand_summary"):
                if not self.demo:
                    self.result.overcurrent_count = hand.io.warnings.latest_sequence - self._warning_start
                reused = previous_hold is hand.last_hold and not (
                    self.motion.estop_request or self.motion.hand_safety.fault
                )
                self.hand_hold = hand.hold_summary(reused=reused)
        with self.motion.cleanup_stage(self.errors, "submission_receipts"):
            for event in self.submission_failures:
                event.update(self.robot.arm_receipts.get(event["command_id"], {}))
                if self.recorder is None:
                    logger.error("%s 提交故障：%s", self.session.source, event)
        if self.teleoperator is not None:
            with self.motion.cleanup_stage(self.errors, "control_reset"):
                self.teleoperator.clear()

    def service_between_episodes(self) -> bool:
        if not self.motion.accepts_operations:
            return False
        self.session.poll_operator()
        if self.motion.accepts_operations:
            self.robot.service_feedback()
        return self.motion.accepts_operations

    def decide_recording(self, *, save: bool) -> bool:
        """在 motion.lock 内调用。D 可以早于录制器创建，收尾开始后不能改判。"""
        if self.save_recording is None:
            self.save_recording = save
        return self.save_recording

    def finish_recording(self, *, closing: bool = False) -> bool:
        if not closing and not self.service_between_episodes():
            return False
        with self.motion.lock:
            if not closing and not self.motion.accepts_operations:
                return False
            save = self.decide_recording(save=True)
        if self.recorder is None:
            return True
        result = self.recorder.finish(
            save=save,
            summary={
                "termination_reason": self.reason,
                "termination_details": self.termination_details,
                "hand_hold": self.hand_hold,
                "error_stages": [stage for stage, _ in self.errors],
                "submission_failures": self.submission_failures,
            },
            arm_receipts=self.robot.arm_receipts,
            service=None if closing else self.service_between_episodes,
        )
        if result is None:
            return False
        if result.errors:
            (stage, primary), *others = result.errors
            if self.errors and self.errors[0][1] is primary:
                # 控制循环可能已因同一写盘异常停机。保留顺序，补上实际故障阶段。
                self.errors[0] = (stage, primary)
            else:
                self.fail(stage, primary)
            for stage, error in others:
                self.motion.record_error(self.errors, stage, error)
            if not closing:
                raise primary
        return True

    def close_recording(self, errors):
        """等待时收到 Ctrl-C 仍要完成最后一次文件处置。"""
        if self.recorder is not None and self.recorder.completion is not None:
            return
        while True:
            try:
                self.finish_recording(closing=True)
                return
            except KeyboardInterrupt as exc:
                self.motion.record_error(errors, "recording_wait", exc)
            except BaseException as exc:  # noqa: BLE001 — 收尾失败归属最后一轮。
                self.fail("recording_finalize", exc)
                return

    def report(self) -> None:
        self.result.hand_hold = self.hand_hold
        self.result.termination_reason = self.reason
        self.result.termination_details = self.termination_details
        self.result.discard_requested = self.save_recording is False
        if self.recorder is not None:
            self.result.raw = self.recorder.result()
        self.result.record_failures(self.submission_failures)
        self.result.errors = [error_detail(stage, exc) for stage, exc in self.errors]
        self.result.log()
