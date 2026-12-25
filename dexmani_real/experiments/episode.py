import time
from functools import partial
from typing import Literal
import numpy as np
from dexmani_real.datasets.raw.recorder import EpisodeRecorder
from dexmani_real.experiments.rollout import dagger, policy
from dexmani_real.kinematics import IKReferenceError
from dexmani_real.kinematics.robot_model import HandTargetRejected, arm_reference_from_feedback
from dexmani_real.observations import snapshot as obs
from dexmani_real.policies.action_chunking import ActionChunkScheduler, ControlClock, WindowEnded
from dexmani_real.retargeting.wrist import StartPoseRejected
from dexmani_real.robots import commands
from dexmani_real.robots.xhand.feedback import tactile_calibration_flags
from dexmani_real.teleoperators.vr.tracking import VRRecovery
from dexmani_real.utils import INITIAL_STATE_TIMEOUT_S, SERVICE_POLL_S, error_detail, logger, reject_if, require, tick_gap, utc_now

EndReason = Literal["cancelled", "operator", "quit", "estop", "failed", "duration_complete"]

class Trial:
    def __init__(self, session, epoch: int, index: int):
        self.session, self.epoch, self.index = session, epoch, index
        self.demo, self.teleoperator = session.demo, session.teleoperator
        self.robot, self.runtime, self.motion = session.robot, session.runtime, session.motion
        self.targets, self.model, self.inputs = self.robot.targets, session.model, session.inputs

        self.recorder: EpisodeRecorder | None = None
        self.save_recording: bool | None = None
        self.errors: list[tuple[str, BaseException]] = []
        self.submission_failures: list[dict] = []
        self.reason: str | None = None
        self.termination_details: str | None = None
        self.deadline_ns: int | None = None
        self.started_utc, self.duration_s = None, 0.0
        self.policy_submissions = self.expert_submissions = self.overcurrent_count = 0
        self.tactile_calibration: dict | None = None

        channels = session.sensors.channels if session.sensors else None
        self.streams = obs.sample_streams(self.robot, channels)
        self.hoi = channels if "cloud" in self.streams else None
        self.tick: np.ndarray | None = None
        self.gap_pending = False
        if self.teleoperator:
            self.teleoperator.clear()
        self.hand_hold, self.ik_reference = None, None
        self.waiting_since_ns: int | None = None
        self._warning_start = self.robot.hand.io.warnings.latest_sequence if self.robot.hand else 0
        if self.demo:
            self.clock = ControlClock(self.teleoperator.period_ns)
            self.phase: dagger.ControlPhase = "EXPERT"
        else:
            self.clock = ActionChunkScheduler(self.runtime, self.inputs.info, self.targets)
            self.phase = "RUNNING"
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
        if self.hoi:
            self.hoi.request_hoi(active=True)
        row = self.wait_for_observation(timeout=cfg.execution.hoi_start_timeout_s if self.hoi else INITIAL_STATE_TIMEOUT_S)
        if not self.demo:
            if session.tactile_channels:
                flags = self.tactile_calibration = tactile_calibration_flags(self.robot.hand.tactile_metadata)
                if any(not flags.items() <= inputs.info.data_processing[k].items() for k in inputs.spec.tactile_fields):
                    logger.warning("请核对训练与当前触觉校准条件 %s", flags)
            self.model.prepare_episode(inputs, row, service=self._poll_preparation)
            self._poll_preparation()
        if session.recording_dir:
            hz = cfg.teleop.control_hz if self.demo else cfg.execution.control_hz
            self.recorder = EpisodeRecorder(session.recording_dir, control_hz=hz, arm_results=self.robot.arm.io.results)
            camera = session.camera_snapshot if session.record_rgbd else None
            self.recorder.start(self.streams, session.metadata, camera, self.robot.hand, None if self.demo else self.index)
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
        deadline = time.monotonic_ns() + int(timeout * 1e9)
        while True:
            self._poll_preparation()
            tick = obs.capture_tick(self.streams)
            if self.demo:
                row = obs.read_vr_observation(self.streams, self.robot, tick=tick)
            else:
                row = self.inputs.get_observation(self.hoi, self.robot, self.streams, tick=tick, payload=not self.model.warmed_up,
                                                  service=self._poll_preparation)
            self.robot.service_feedback(row)
            issue = self.robot.feedback_issue(row) or self.recording_camera_issue()
            issue = issue or (self.teleoperator.packet_issue(row) if self.demo else row.alignment_issue())
            issue = issue or (None if row.sampled_since(after_ns) else "initial_joint_feedback_unavailable")
            reject_if(time.monotonic_ns() >= deadline, issue or "initial_observation_timeout", commands.FeedbackUnavailable)
            if not issue:
                if not self.demo:
                    arm_reference_from_feedback(row.arm["qpos"], self.robot.arm_lower, self.robot.arm_upper)
                return row
            time.sleep(SERVICE_POLL_S)

    def service_control(self, timeout=0, *, phase=None):
        self.session.poll_operator(timeout=timeout)
        self.robot.service_feedback()
        if self.should_end():
            return False
        self.check_motion()
        if not self.demo:
            policy.check_stall(self)
        if phase is not None and phase == self.phase:
            policy.check_tracking(self)
        return phase is None or phase == self.phase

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
            demo_phase = "PAUSED" if holding else "TELEOP"
            self.open_tick(demo_phase if self.demo else self.phase)
        try:
            if skipped is None:
                return self.observe_transition()
            if self.phase in dagger.HUMAN_PHASES:
                return dagger.run_expert_tick(self)
            if holding and self.robot.arm_hold_pending:
                return self.skip("arm_hold_pending")
            previous = self.targets.last
            policy.run_policy_tick(self, skipped)
        except (StartPoseRejected, IKReferenceError, HandTargetRejected, WindowEnded) as exc:
            return self.stop(str(exc))
        unchanged = self.phase == "RUNNING" and self.targets.last is previous and not self.motion.stop_signal.is_set()
        renewal_ns = clock.next_step_ns + self.runtime.hand.submission_budget_ns
        if unchanged and not self.should_end() and self.targets.expired(renewal_ns):
            self.stop("handoff_missed")

    def observe_transition(self):  # 未到下一控制拍时只推进停稳判定和健康检查。
        if self.phase not in dagger.HUMAN_PHASES:
            policy.check_tracking(self)
        if self.phase in dagger.RETURN_PHASES:
            dagger.observe_return(self)
        elif self.phase == "TAKEOVER_PENDING" and not self.robot.arm_hold_pending:
            assert self.recovery
            self.recovery.observe()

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
            tick["generation"], self.gap_pending = int(tick["generation"]) + 1, False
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
        camera = self.streams["camera"]
        seq = camera.latest_sequence if self.tick is None else int(self.tick["camera_sequence"])
        packet = camera.read_sequence(seq, fields=("timestamp_ns", )) if seq else None
        issue = obs.source_issue("camera_source", packet, self.runtime.camera.max_frame_age_s)
        if issue and self.tick is not None:  # 准备阶段可等待新帧，正式录制时缺帧需要标记截断。
            assert self.recorder
            self.recorder.truncated = issue
            self.stop(issue)
        return issue

    def event(self, name, stamp_ns=None):
        if name and self.recorder:
            self.recorder.events.append((stamp_ns if stamp_ns is not None else time.monotonic_ns(), self.recorder.tick_index, name))

    def mark_gap(self):
        if not self.gap_pending:
            self.event("gap")
            self.gap_pending = True
            if isinstance(self.clock, ActionChunkScheduler):
                self.clock.invalidate()

    def skip(self, reason):
        assert self.tick is not None
        self.tick["skip_reason"] = reason

    def submit_target(self, command, arm_expires_ns, request=None, *, submit_by_ns=None, origin=None, state=None):
        recorder = self.recorder

        def failed(event):
            event.update(source=request.source if request else "hold", tick=recorder.tick_index if recorder else -1)
            if request:
                event.update(mapping=request.mapping, request_slot=request.request_slot, action_index=request.action_index,
                             request=commands.target_values(request.values))
            if not recorder:
                logger.error("%s 提交故障：%s", self.session.source, event)
            self.submission_failures.append(event)

        register = partial(recorder.add_command, request=request) if recorder else None
        submit_by_ns = self.tick_deadline() if request and submit_by_ns is None else submit_by_ns
        submission = self.robot.send_action(command, arm_expires_ns, submit_by_ns, register=register, failed=failed, origin=origin,
                                            state=state)
        return submission if submission is not None else self.skip("insufficient_budget")

    def set_phase(self, phase: dagger.ControlPhase) -> None:
        if phase == self.phase:
            return
        if phase == "RETURNING" and self.waiting_since_ns is None:
            self.waiting_since_ns = time.monotonic_ns()  # 交还首步未提交时，再次停稳不能重置超时。
        self.phase = phase
        self.event(phase)
        logger.info("控制状态 %s", phase)

    def control_changed(self) -> bool:
        phase = self.phase
        if self.teleoperator:
            self.session.poll_operator()
        return self.phase != phase or self.should_end()

    def begin_hold(self, phase: dagger.ControlPhase, *, event=None):
        """交接时同时作废预测和 IK 参考。普通丢帧只作废预测。"""
        if phase == self.phase or self.should_end():
            return
        self.event(event)
        if phase == "TAKEOVER_PENDING" and self.model:
            self.model.discarded, self.waiting_since_ns = True, None
        braking = self.phase in ("RUNNING", "EXPERT") or self.recovery is None
        self.ik_reference = None
        self.teleoperator.clear()
        self.mark_gap()
        self.set_phase(phase)
        self.recovery = None if braking else VRRecovery(self.robot, self.teleoperator)
        if phase == "EXPERT_PAUSED":
            logger.warning("人工跟随暂停。保持稳定后按 V 接管，或按 S 结束。")
        if braking and self.clock.started_ns is not None:
            self.refresh_hold()

    def refresh_hold(self):
        if self.recovery is not None and (time.monotonic_ns() < self.next_arm_hold_ns or self.robot.arm_hold_pending):
            return
        self.check_motion()
        self.robot.require_feedback()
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
        if isinstance(self.clock, ActionChunkScheduler):
            self.clock.invalidate()
        if self.hoi:
            self.hoi.request_hoi(active=False)

    def fail(self, stage: str, error: BaseException) -> None:
        preparing = self.clock.started_ns is None
        stage = "preparation" if preparing and stage == "control" else stage
        self.motion.record_error(self.errors, stage, error)
        self.motion.cleanup(self.errors, "episode_stop", self.stop, stage, reason="failed")
        self.reason = "preparation_failed" if preparing and not self.demo else "failed"  # 保留首次停止的时间和操作原因。

    def _stop_control(self) -> None:  # 停机回执属于本轮。即使停机失败也要冻结录制并报告故障。
        hand, cleanup = self.robot.hand, partial(self.motion.cleanup, self.errors)
        previous = hand and hand.last_hold
        cleanup("stop", self.robot.stop)
        if self.recorder:
            cleanup("recording_seal", self.recorder.seal, self.submission_failures)
        if hand:
            reused = previous is hand.last_hold and not (self.motion.estop_request or self.motion.hand_safety.fault)
            self.hand_hold = cleanup("hand_summary", hand.hold_summary, reused=reused)
            self.overcurrent_count = hand.io.warnings.latest_sequence - self._warning_start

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
        if recorder := self.recorder:
            summary = self.summary() | {"error_stages": [stage for stage, _ in self.errors]}
            if not recorder.finish(self.save_recording, summary, service):
                return False
            for stage, error in recorder.errors:
                self.fail(stage, error)
            if recorder.errors and not closing:
                raise recorder.errors[0][1]
        return True

    def summary(self):
        return {
            "termination_reason": self.reason, "termination_details": self.termination_details, "hand_hold": self.hand_hold,
            "submission_failures": self.submission_failures
        }

    def report(self):
        interventions = [e for e in self.submission_failures if e["source"] == "expert"]
        assisted = bool(self.expert_submissions or any(e["arm_published_ns"] is not None for e in interventions))
        uncertain = any(e["outcome"] == "submission_unknown" for e in interventions)
        raw = self.recorder and self.recorder.raw
        fields = ("index", "started_utc", "duration_s", "policy_submissions", "expert_submissions", "tactile_calibration",
                  "overcurrent_count")
        report = self.summary() | {k: getattr(self, k) for k in fields}
        report.update(assisted=None if uncertain and not assisted else assisted, discard_requested=self.save_recording is False,
                      raw=raw, errors=[error_detail(*error) for error in self.errors])
        if self.submission_failures and raw and raw["status"] == "published":
            report["submission_failures"] = [{"command_id": e["command_id"], "episode": f'{raw["path"]}/episode.json'}
                                             for e in self.submission_failures]
        return report
