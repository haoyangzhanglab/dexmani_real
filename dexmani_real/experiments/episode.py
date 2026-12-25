import time
from collections import deque
from functools import partial
from typing import Literal
import numpy as np
from dexmani_real.datasets.raw.recorder import EpisodeRecorder
from dexmani_real.experiments.rollout import dagger, policy
from dexmani_real.kinematics import IKReferenceError
from dexmani_real.kinematics.robot_model import HandTargetRejected, arm_reference_from_feedback
from dexmani_real.observations import snapshot as obs
from dexmani_real.policies.action_chunking import ActionChunkScheduler, ControlClock
from dexmani_real.retargeting.wrist import StartPoseRejected
from dexmani_real.robots import commands
from dexmani_real.robots.xhand.feedback import tactile_calibration_flags
from dexmani_real.teleoperators.vr.tracking import VRRecovery
from dexmani_real.utils import INITIAL_STATE_TIMEOUT_S, SERVICE_POLL_S, error_detail, logger, require, tick_gap, utc_now

EndReason = Literal["cancelled", "operator", "quit", "estop", "failed", "duration_complete"]

class Trial:
    def __init__(self, session, epoch: int, index: int):
        self.session, self.epoch, self.demo = session, epoch, session.demo
        self.robot, self.runtime, self.motion = session.robot, session.runtime, session.motion
        self.teleoperator = session.teleoperator
        self.recorder: EpisodeRecorder | None = None
        self.save_recording: bool | None = None
        self.errors: list[tuple[str, BaseException]] = []
        self.submission_failures: list[dict] = []
        self.reason: str | None = None
        self.termination_details: str | None = None
        self.deadline_ns: int | None = None
        self.targets, self.model, self.inputs = self.robot.targets, session.model, session.inputs
        self.channels = session.sensors.channels if session.sensors else None
        self.streams = obs.sample_streams(self.robot, self.channels)
        self.tick: np.ndarray | None = None
        self.gap_pending = False
        self.index, self.started_utc, self.duration_s = index, None, 0.0
        self.policy_submissions = self.expert_submissions = self.overcurrent_count = 0
        self.hand_hold = None
        self.tactile_calibration: dict | None = None
        if self.teleoperator:
            self.teleoperator.clear()
        self.waiting_since_ns: int | None = None
        self.ik_reference = self.discarded_request = None
        self._warning_start = self.robot.hand.io.warnings.latest_sequence if self.robot.hand and not self.demo else 0
        if self.demo:
            self.clock = ControlClock(self.teleoperator.period_ns)
        else:
            self.history: deque[obs.Observation] = deque(maxlen=self.inputs.info.n_obs_steps)
            run, budget = self.runtime.execution, self.runtime.hand.submission_budget_ns
            self.stall_ns = round(run.policy_stall_timeout_s * 1e9)
            self.clock = ActionChunkScheduler(run, self.inputs.info.future_steps, targets=self.targets, submission_budget_ns=budget)
        self.phase: dagger.ControlPhase = "EXPERT" if self.demo else "RUNNING"
        self.next_arm_hold_ns = 0  # 准备时已离合，首拍即发布保持。
        self.recovery: VRRecovery | None = None

    def run(self):
        try:
            self.prepare()
            while self.reason is None:
                delay = max(0, self.clock.next_step_ns - time.monotonic_ns()) / 1e9
                if self.service_control(min(SERVICE_POLL_S, delay)):
                    self.run_control_tick()
        except commands.OperationCancelled as exc:
            self.robot.check_health()
            self.session.poll_operator()
            self.stop(str(exc))
        except BaseException as exc:
            self.fail("control", exc)
            raise
        finally:
            self.motion.stop_signal.set()
            self._stop_control()
        if self.errors:
            raise self.errors[0][1]

    def prepare(self):
        session, cfg, inputs = self.session, self.runtime, self.inputs
        self._poll_preparation()
        self.robot.stop()
        hoi = not self.demo and inputs.spec.hoi
        if hoi:
            assert self.channels
            self.channels.request_hoi(active=True)
        row = self.wait_for_observation(timeout=cfg.execution.hoi_start_timeout_s if hoi else INITIAL_STATE_TIMEOUT_S)
        if not self.demo:
            if session.tactile_channels:
                flags = tactile_calibration_flags(self.robot.hand.tactile_metadata)
                self.tactile_calibration = flags
                for name in inputs.spec.tactile_fields:
                    if not flags.items() <= inputs.info.data_processing[name].items():
                        logger.warning("请核对训练与当前触觉校准条件 %s", flags)
            self.model.prepare_episode(inputs, row, service=self._poll_preparation)
            self._poll_preparation()
        if session.recording_dir:
            hz = cfg.teleop.control_hz if self.demo else cfg.execution.control_hz
            self.recorder = EpisodeRecorder(session.recording_dir, control_hz=hz, arm_results=self.robot.arm.io.results)
            camera = session.camera_snapshot if session.record_rgbd else None
            metadata = {
                "task_label": session.task_name, "collection_source": session.source,
                "effective_parameters": session.effective_parameters
            }
            self.recorder.start(self.streams, metadata, camera, self.robot.hand, None if self.demo else self.index)
            self.wait_for_observation(after_ns=time.monotonic_ns())
        self.robot.prepare_streaming(self.epoch, period_ns=self.clock.dt_ns, service=self._poll_preparation)
        self.wait_for_observation()
        with self.motion.lock:
            self.check_motion()
            self.clock.started_ns = now = time.monotonic_ns()
        if session.max_duration_s is not None:
            self.deadline_ns = now + int(session.max_duration_s * 1e9)
        self.started_utc = utc_now()

    def _poll_preparation(self):
        self.session.poll_operator()
        self.robot.service_feedback()
        self.motion.hand_safety.require_ready()
        require(self.motion.operation_current(self.epoch), "preparation cancelled", commands.OperationCancelled)

    def wait_for_observation(self, *, after_ns=0, timeout=INITIAL_STATE_TIMEOUT_S):
        """每个阻塞阶段之后重读。用于准入的实测与配图必须在最后一次检查时仍然有效。"""
        cfg = self.runtime
        deadline = time.monotonic_ns() + int(timeout * 1e9)
        while True:
            self._poll_preparation()
            tick = obs.capture_tick(self.streams)
            if self.demo:
                row = obs.read_vr_observation(self.channels, self.robot, tick=tick)
            else:
                row = self.inputs.get_observation(self.channels, self.robot, self.streams, tick=tick,
                                                  payload=not self.model.warmed_up, service=self._poll_preparation)
            self.robot.service_feedback(row)
            issue = row.feedback_issue(cfg.arm, cfg.hand) or self.recording_camera_issue()
            issue = issue or (self.teleoperator.packet_issue(row) if self.demo else row.alignment_issue())
            if not issue and not row.sampled_since(after_ns):
                issue = "initial_joint_feedback_unavailable"
            if time.monotonic_ns() >= deadline:
                raise commands.FeedbackUnavailable(issue or "initial_observation_timeout")
            if not issue:
                if not self.demo:
                    arm_reference_from_feedback(row.arm["qpos"], self.robot.arm_lower, self.robot.arm_upper)
                return row
            time.sleep(SERVICE_POLL_S)

    def service_control(self, timeout):
        self.session.poll_operator(timeout=timeout)
        self.robot.service_feedback()
        if self.should_end():
            return False
        self.check_motion()
        if not self.demo:
            policy.check_stall(self)
        return True

    def run_control_tick(self):
        if not self.demo:
            policy.collect_prediction(self)
        if self.should_end():
            return
        holding = self.phase not in ("RUNNING", "EXPERT")
        if holding:
            self.refresh_hold()
        clock = self.clock
        skipped = clock.advance(time.monotonic_ns())
        if skipped is not None:
            phase = ("PAUSED" if holding else "TELEOP") if self.demo else self.phase
            self.open_tick(phase)
        try:
            if self.phase in dagger.HUMAN_PHASES:
                return dagger.run_expert_tick(self, due=skipped is not None)
            if skipped is None:
                policy.check_tracking(self)
                if self.phase in dagger.RETURN_PHASES:
                    dagger.observe_return(self)
                return
            if holding and self.robot.arm_hold_pending:
                return self.skip("arm_hold_pending")
            previous = self.targets.last
            policy.run_policy_tick(self, skipped)
        except (StartPoseRejected, IKReferenceError, HandTargetRejected) as exc:
            return self.stop(str(exc))
        if self.phase != "RUNNING" or self.targets.last is not previous or self.motion.stop_signal.is_set():  # 旧目标到期前制动。
            return
        if not self.should_end() and self.targets.expired(clock.next_step_ns + self.runtime.hand.submission_budget_ns):
            self.stop("handoff_missed")

    def open_tick(self, phase):
        planned_ns, previous = self.clock.slot_time(self.clock.last_slot), self.tick
        tick = obs.capture_tick(self.streams, planned_ns, phase)
        if previous is not None:
            tick["camera_floor"], tick["generation"] = previous["camera_floor"], previous["generation"]
            elapsed = planned_ns - int(previous["planned_ns"])
            if tick_gap(elapsed, int(tick["control_ns"] - previous["control_ns"]), self.clock.dt_ns):
                self.mark_gap()
        if self.gap_pending:
            floor = int(previous["camera_sequence"]) + 1 if previous is not None else 0
            tick["camera_floor"] = max(int(tick["camera_sequence"]), floor)
            tick["generation"] += 1
            self.gap_pending = False
            self.clear_predictions()
            if self.recovery:
                self.recovery.reset()
        tick["slot"], self.tick = self.clock.last_slot, tick
        if self.recorder:
            self.recorder.ticks.append(tick)  # 保留本拍引用，求解或下发期间仍可能补记跳过原因。

    def tick_deadline(self, extra_ns=None):
        return self.targets.limit(min(x for x in (self.clock.next_step_ns, self.deadline_ns, extra_ns) if x is not None))

    def should_end(self) -> bool:
        now = time.monotonic_ns()
        if self.deadline_ns is not None and now >= self.deadline_ns:
            self.stop("max_record_duration" if self.demo else "duration_timeout", reason="duration_complete")
        elif self.clock.started_ns is not None and self.targets.expired(now):
            self.stop("target_expired")
        return self.reason is not None

    def check_motion(self):
        if self.recorder:
            self.recorder.check_accepting()
        if self.teleoperator:
            self.session.sensors.check()
        if not self.motion.streaming_allowed(self.epoch):
            self.robot.check_motion_allowed()
            raise commands.OperationCancelled("operation cancelled")

    def recording_camera_issue(self):
        if not self.session.record_rgbd:
            return None
        assert self.channels
        camera = self.channels.camera
        seq = camera.latest_sequence if self.tick is None else int(self.tick["camera_sequence"])
        packet = camera.read_sequence(seq, fields=("timestamp_ns", )) if seq else None
        return obs.source_issue("camera_source", packet, self.runtime.camera.max_frame_age_s)

    def check_recording_camera(self) -> bool:
        if not (issue := self.recording_camera_issue()):
            return True
        assert self.recorder is not None
        self.recorder.truncated = issue
        self.stop(issue)
        return False

    def event(self, name, stamp_ns=None):
        if self.recorder:
            stamp = time.monotonic_ns() if stamp_ns is None else stamp_ns
            self.recorder.events.append((stamp, self.recorder.tick_index, name))

    def mark_gap(self):
        if not self.gap_pending:
            self.event("gap")
            self.gap_pending = True

    def skip(self, reason):
        assert self.tick is not None
        self.tick["skip_reason"] = reason

    def submit_target(self, command, arm_expires_ns, request=None, *, submit_by_ns=None, origin=None, state=None):
        recorder = self.recorder
        if request is not None:
            if submit_by_ns is None:
                submit_by_ns = self.tick_deadline()
            budget = self.runtime.hand.submission_budget_ns if command.hand_qpos is not None else 0
            if time.monotonic_ns() + budget >= submit_by_ns:
                return self.skip("insufficient_budget")

        def failed(event):
            event.update(source=request.source if request else "hold", tick=recorder.tick_index if recorder else -1)
            self.submission_failures.append(event)

        register = partial(recorder.add_command, request=request) if recorder else None
        submission = self.robot.send_action(command, arm_expires_ns, submit_by_ns, register=register, failed=failed, origin=origin,
                                            state=state)
        if submission is None:
            self.skip("insufficient_budget")
        return submission

    def set_phase(self, phase: dagger.ControlPhase) -> None:
        if phase == self.phase:
            return
        if phase == "TAKEOVER_PENDING" and self.model is not None:
            self.discarded_request = self.model.request
            self.waiting_since_ns = None
        elif phase == "RETURNING" and self.waiting_since_ns is None:
            self.waiting_since_ns = time.monotonic_ns()  # 交还首步未提交时，再次停稳不能重置超时。
        self.event(phase)
        self.phase = phase
        logger.info("控制状态 %s", phase)

    def control_changed(self) -> bool:  # V 由主线程处理。求解期间若收到了切换请求，本拍的旧动作就作废。
        if self.teleoperator is None:
            return False
        phase = self.phase
        self.session.poll_operator()
        return self.reason is not None or self.phase != phase

    def clear_predictions(self) -> None:
        if isinstance(self.clock, ActionChunkScheduler):
            self.history.clear()
            self.clock.clear()

    def begin_hold(self, phase: dagger.ControlPhase):
        """交接时同时作废预测和 IK 参考。普通丢帧只作废预测。"""
        if phase == self.phase or self.should_end():
            return
        braking = self.phase in ("RUNNING", "EXPERT") or self.recovery is None
        self.clear_predictions()
        self.ik_reference = None
        self.teleoperator.clear()
        self.mark_gap()
        self.set_phase(phase)
        self.recovery = None
        if phase == "EXPERT_PAUSED":
            logger.warning("人工跟随暂停。保持稳定后按 V 接管，或按 S 结束。")
        if self.clock.started_ns is not None:
            if braking:
                self.refresh_hold()
            else:
                self.recovery = VRRecovery(self.robot, self.teleoperator)

    def refresh_hold(self):
        if self.recovery is not None and (time.monotonic_ns() < self.next_arm_hold_ns or self.robot.arm_hold_pending):
            return
        self.check_motion()
        self.robot.read_state().require_feedback(self.runtime.arm, self.runtime.hand)
        lease = int(self.teleoperator.config.target_max_age_s * 1e9) if self.demo else commands.COMMAND_LEASE_NS
        submission = self.submit_target(commands.ARM_HOLD, time.monotonic_ns() + lease)
        self.next_arm_hold_ns = submission.arm_published_ns + lease // 2
        if self.recovery is None:
            if self.runtime.hand.enabled:
                stamp = self.robot.hand.hold(deadline_ns=submission.submit_by_ns, check_abort=self.check_motion)
                self.event("hand_hold", stamp)
            self.recovery = VRRecovery(self.robot, self.teleoperator)

    def stop(self, detail: str, *, reason: EndReason = "cancelled"):
        if self.reason is not None:
            return
        ended_ns = time.monotonic_ns()
        self.motion.stop_signal.set()
        started_ns, self.reason = self.clock.started_ns, reason
        if started_ns is not None:
            self.duration_s = (ended_ns - started_ns) / 1e9
        elif not self.demo:
            self.reason = "preparation_failed" if reason == "failed" else "start_cancelled"
        self.termination_details = detail
        logger.info("第 %s 轮结束 %s (%s)", self.index, self.reason, detail)
        self.clear_predictions()
        if self.inputs and self.inputs.spec.hoi:
            assert self.channels
            self.channels.request_hoi(active=False)

    def fail(self, stage: str, error: BaseException) -> None:
        preparing = self.clock.started_ns is None
        if preparing and stage == "control":
            stage = "preparation"
        self.motion.record_error(self.errors, stage, error)
        with self.motion.cleanup_stage(self.errors, "episode_stop"):
            self.stop(stage, reason="failed")
        self.reason = "preparation_failed" if preparing and not self.demo else "failed"  # 保留首次停止的时间和操作原因。

    def _stop_control(self) -> None:  # 停机回执属于本轮。即使停机失败也要冻结录制并报告故障。
        hand = self.robot.hand
        previous_hold = hand.last_hold if hand is not None else None
        with self.motion.cleanup_stage(self.errors, "stop"):
            self.robot.stop()
        if self.recorder is not None:
            with self.motion.cleanup_stage(self.errors, "recording_seal"):
                self.recorder.seal()
        if hand is not None:
            with self.motion.cleanup_stage(self.errors, "hand_summary"):
                if not self.demo:
                    self.overcurrent_count = hand.io.warnings.latest_sequence - self._warning_start
                reused = previous_hold is hand.last_hold and not (self.motion.estop_request or self.motion.hand_safety.fault)
                self.hand_hold = hand.hold_summary(reused=reused)
        with self.motion.cleanup_stage(self.errors, "submission_receipts"):
            for event in self.submission_failures:
                if self.recorder:
                    event.update(self.recorder.receipts.get(event["command_id"], {}))
                else:
                    logger.error("%s 提交故障：%s", self.session.source, event)

    def service_between_episodes(self) -> bool:
        if self.motion.accepts_operations:
            self.session.poll_operator()
            if self.motion.accepts_operations:
                self.robot.service_feedback()
        return self.motion.accepts_operations

    def finalize(self, *, closing: bool = False) -> bool:
        """每轮先回收预测，再按最终结果发布 Raw。退出时模型已执行关闭等待。"""
        service = None if closing else self.service_between_episodes
        if self.model is not None:
            try:
                policy.collect_prediction(self, service, closing=closing)
            except Exception as exc:  # noqa: BLE001
                self.fail("preparation" if self.clock.started_ns is None else "prediction", exc)
                self.motion.request_quit()
        with self.motion.lock:
            if not closing and not self.motion.accepts_operations:
                return False
            self.save_recording = self.save_recording is not False
        if not self.recorder:
            return True
        if not self.recorder.finish(self.save_recording, self.summary(), service):
            return False
        for stage, error in self.recorder.errors:
            self.fail(stage, error)
        if self.recorder.errors and not closing:
            raise self.recorder.errors[0][1]
        return True

    def summary(self):
        return {
            "termination_reason": self.reason, "termination_details": self.termination_details, "hand_hold": self.hand_hold,
            "submission_failures": self.submission_failures, "error_stages": [stage for stage, _ in self.errors]
        }

    def report(self):
        interventions = [e for e in self.submission_failures if e["source"] == "expert"]
        assisted = bool(self.expert_submissions or any(e["arm_published_ns"] is not None for e in interventions))
        uncertain = any(e["outcome"] == "submission_unknown" for e in interventions)
        report = self.summary()
        report.update(index=self.index, started_utc=self.started_utc, duration_s=self.duration_s)
        report.update(policy_submissions=self.policy_submissions, expert_submissions=self.expert_submissions)
        report.update(tactile_calibration=self.tactile_calibration, overcurrent_count=self.overcurrent_count)
        report["assisted"] = None if uncertain and not assisted else assisted
        report["discard_requested"] = self.save_recording is False
        report["raw"] = self.recorder.raw if self.recorder else None
        report["errors"] = [error_detail(stage, error) for stage, error in self.errors]
        return report
