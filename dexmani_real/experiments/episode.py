import time
from functools import partial
from typing import Literal
import numpy as np
from dexmani_real import utils
from dexmani_real.datasets.raw.recorder import EpisodeRecorder
from dexmani_real.datasets.raw.schema import NORMAL_ENDINGS
from dexmani_real.experiments.rollout import dagger, policy
from dexmani_real.kinematics import IKReferenceError
from dexmani_real.kinematics.robot_model import HandTargetRejected, arm_reference_from_feedback
from dexmani_real.observations import snapshot as obs
from dexmani_real.policies.action_chunking import ActionChunkScheduler, ControlClock, WindowEnded, policy_control_hz
from dexmani_real.retargeting.wrist import StartPoseRejected
from dexmani_real.robots import commands
from dexmani_real.robots.xhand.feedback import tactile_calibration_flags
from dexmani_real.teleoperators.vr.tracking import VRRecovery
from dexmani_real.utils import INITIAL_STATE_TIMEOUT_S, SERVICE_POLL_S, error_detail, logger, reject_if, require, utc_now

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
        self.play_start_sound = self.demo
        self.overcurrent_count = 0
        self.tactile_calibration: dict | None = None

        channels = session.sensors.channels if session.sensors else None
        self.streams = obs.sample_streams(self.robot, channels)
        self.hoi = channels if "cloud" in self.streams else None
        self.tick: np.ndarray | None = None
        # 等待推理或点云时可能切换控制权，旧结果不能用于新控制段。
        self.generation = 0
        self.new_segment = False

        if self.teleoperator:
            self.teleoperator.clear()
        self.hand_hold, self.ik_reference = None, None
        self.waiting_since_ns: int | None = None
        self._warning_start = self.robot.hand.io.warnings.latest_sequence if self.robot.hand else 0

        self.clock = (
            ControlClock(self.teleoperator.period_ns)
            if self.demo else ActionChunkScheduler(self.runtime, self.inputs.info, self.targets)
        )
        # 交接期间 phase 保持 HOLD，首条动作完整提交后才切换到 desired。
        owner: dagger.Owner = "EXPERT" if self.demo else "POLICY"
        self.phase: dagger.ControlPhase = owner
        self.desired: dagger.Owner | None = owner
        self.recovery: VRRecovery | None = None

    def run(self):
        try:
            self.prepare()
            while self.reason is None:
                delay_s = max(0, self.clock.next_step_ns - time.monotonic_ns()) / 1e9
                if self.service_control(min(SERVICE_POLL_S, delay_s)):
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
        timeout_s = cfg.execution.hoi_start_timeout_s if self.hoi else INITIAL_STATE_TIMEOUT_S
        row = self.wait_for_observation(timeout=timeout_s)

        if not self.demo:
            if session.tactile_channels:
                flags = self.tactile_calibration = tactile_calibration_flags(self.robot.hand.tactile_metadata)
                if any(
                    not flags.items() <= inputs.info.data_processing[field].items()
                    for field in inputs.spec.tactile_fields
                ):
                    logger.warning("请核对训练与当前触觉校准条件 %s", flags)

            self.model.prepare_episode(inputs, row.aligned, service=self._poll_preparation)
            self._poll_preparation()

        if session.recording_dir:
            control_hz = cfg.teleop.control_hz if self.demo else policy_control_hz(inputs.info)
            self.recorder = EpisodeRecorder(session.recording_dir, control_hz=control_hz, arm_results=self.robot.arm.io.results)
            camera = session.camera_snapshot if session.record_rgbd else None
            self.recorder.start(
                self.streams, session.metadata, camera, self.robot.hand,
                None if self.demo else self.index,
            )
            self.wait_for_observation(after_ns=time.monotonic_ns())

        self.robot.prepare_streaming(self.epoch, period_ns=self.clock.dt_ns, service=self._poll_preparation)
        self.wait_for_observation()

        with self.motion.lock:
            self.check_motion()
            self.clock.started_ns = now_ns = time.monotonic_ns()
        if cfg.run.max_duration_s != "none":
            self.deadline_ns = now_ns + int(cfg.run.max_duration_s * 1e9)
        self.started_utc = utc_now()

    def _poll_preparation(self):
        self.session.poll_operator()
        self.robot.service_feedback()
        self.motion.hand_safety.require_ready()
        require(self.motion.operation_current(self.epoch), "preparation cancelled", commands.OperationCancelled)

    def wait_for_observation(self, *, after_ns=0, timeout=INITIAL_STATE_TIMEOUT_S):
        """每个阻塞阶段之后重读。用于准入的实测与配图必须在最后一次检查时仍然有效。"""
        deadline_ns = time.monotonic_ns() + int(timeout * 1e9)
        while True:
            self._poll_preparation()
            tick = obs.capture_tick(self.streams)
            if self.demo:
                row = obs.read_vr_observation(self.streams, self.robot, tick=tick)
            else:
                row = self.inputs.get_observation(
                    self.hoi, self.robot, self.streams,
                    tick=tick,
                    payload=not self.model.warmed_up,
                    service=self._poll_preparation,
                )

            self.robot.service_feedback(row)
            issue = self.robot.feedback_issue(row) or self.recording_issue(tick, preparing=True)
            issue = issue or (self.teleoperator.packet_issue(row) if self.demo else row.alignment_issue())
            if not issue and not row.sampled_since(after_ns):
                issue = "initial_joint_feedback_unavailable"

            reject_if(
                time.monotonic_ns() >= deadline_ns,
                issue or "initial_observation_timeout",
                commands.FeedbackUnavailable,
            )
            if not issue:
                if not self.demo:
                    arm_reference_from_feedback(row.arm["qpos"], self.robot.arm_lower, self.robot.arm_upper)
                return row
            time.sleep(SERVICE_POLL_S)

    def service_control(self, timeout=0, *, generation=None):
        self.session.poll_operator(timeout=timeout)
        self.robot.service_feedback()
        if self.should_end():
            return False
        self.check_motion()
        if not self.demo:
            policy.check_stall(self)
        if generation is not None:
            if generation != self.generation:
                return False
            policy.check_tracking(self)
        return True

    def run_control_tick(self):
        if not self.demo:
            policy.collect_prediction(self)
        if self.should_end():
            return

        in_hold = self.phase == "HOLD"
        if in_hold:
            self.refresh_hold()

        clock = self.clock
        skipped = clock.advance(time.monotonic_ns())
        try:
            if skipped is None:
                return self.observe_transition()

            self.open_tick(skipped)
            if in_hold and self.robot.arm_hold_pending:
                return self.skip("arm_hold_pending")
            if self.desired is None:
                return self.skip("expert_paused")
            if self.desired == "EXPERT":
                return dagger.run_expert_tick(self)

            if self.phase == "POLICY":
                self.start_policy_wait()
            last_submission = self.targets.last
            policy.run_policy_tick(self, skipped)
        except (StartPoseRejected, IKReferenceError, HandTargetRejected, WindowEnded) as exc:
            return self.stop(str(exc))

        # 策略本拍没有提交新目标时，旧目标必须能覆盖下拍的联合提交。
        no_new_submission = (
            self.phase == "POLICY"
            and self.targets.last is last_submission
            and not self.motion.stop_signal.is_set()
        )
        next_submit_by_ns = clock.next_step_ns + self.runtime.hand.submission_budget_ns
        if no_new_submission and not self.should_end() and self.targets.expired(next_submit_by_ns):
            self.stop("handoff_missed")

    def observe_transition(self):
        if self.desired == "POLICY":
            policy.check_tracking(self)
        if self.phase == "HOLD" and self.desired is not None and not self.robot.arm_hold_pending:
            self.observe_recovery()

    def start_policy_wait(self):
        if self.waiting_since_ns is None:
            self.waiting_since_ns = time.monotonic_ns()

    def observe_recovery(self, row=None):
        """交还策略时从停稳后的首拍计时。若再次移动，作废预测但保留超时起点。"""
        assert self.recovery is not None
        state = self.recovery.observe(row)
        if self.desired == "POLICY":
            assert isinstance(self.clock, ActionChunkScheduler)
            if state is None and self.clock.history:
                self.clock.invalidate()
            elif state is not None and row is not None:
                self.start_policy_wait()
        return state

    def open_tick(self, skipped):
        planned_ns, prev_tick = self.clock.slot_time(self.clock.last_slot), self.tick
        tick = obs.capture_tick(self.streams, planned_ns, self.phase)
        tick["slot"], tick["generation"] = self.clock.last_slot, self.generation

        # 切段后，HOI 跟踪不能再引用上一段已可见的相机帧。
        if self.new_segment:
            first_seq = int(prev_tick["camera_sequence"]) + 1 if prev_tick is not None else 0
            tick["camera_floor"] = max(int(tick["camera_sequence"]), first_seq)
            self.new_segment = False
        elif prev_tick is not None:
            tick["camera_floor"] = prev_tick["camera_floor"]

        self.tick = tick
        if skipped and isinstance(self.clock, ActionChunkScheduler):
            self.clock.invalidate()

        if not self.recorder:
            return
        self.recorder.ticks.append(tick)
        if self.recorder.first_issue is not None:
            return

        issue = self.recording_issue(tick)
        if prev_tick is not None and utils.tick_gap(
            planned_ns - int(prev_tick["planned_ns"]),
            int(tick["control_ns"] - prev_tick["control_ns"]),
            self.clock.dt_ns,
        ):
            issue = "control_gap"
        if issue:
            self.recorder.first_issue = issue
            self.event(issue)
            logger.warning("录制异常 %s，若保存 Raw，导出时将拒绝本轮", issue)

    def tick_deadline(self, extra_ns=None):
        deadlines = self.clock.next_step_ns, self.deadline_ns, extra_ns
        return self.targets.limit(min(deadline for deadline in deadlines if deadline is not None))

    def should_end(self) -> bool:
        now_ns = time.monotonic_ns()
        if self.deadline_ns is not None and now_ns >= self.deadline_ns:
            self.stop("duration_timeout", reason="duration_complete")
        elif self.clock.started_ns is not None and self.targets.expired(now_ns):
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

    def recording_issue(self, tick, *, preparing=False):
        # 准备阶段按读取后的当前时间检查相机。录制质量只看冻结该拍时已可见的样本。
        cutoff_ns = None if preparing else int(tick["cutoff_ns"])
        if self.session.record_rgbd:
            camera = self.streams["camera"]
            camera_seq = int(tick["camera_sequence"])
            packet = camera.read_sequence(camera_seq, fields=("timestamp_ns", )) if camera_seq else None
            if issue := obs.source_issue("camera_source", packet, self.runtime.camera.max_frame_age_s, now_ns=cutoff_ns):
                return issue

        if not preparing and self.robot.hand and self.session.tactile_channels:
            if not tick["hand_sequence"]:
                return "tactile_unavailable"
            fields = [f"tactile_{channel}_timestamp_ns" for channel in self.session.tactile_channels]
            packet = self.streams["hand"].read_sequence(int(tick["hand_sequence"]), fields=fields)
            for key in fields:
                if not utils.sample_is_fresh(packet[key].min(), self.runtime.hand.tactile_max_age_s, cutoff_ns):
                    return key.removesuffix("_timestamp_ns") + "_stale"
        return None

    def event(self, name, stamp_ns=None):
        if self.recorder:
            timestamp_ns = stamp_ns if stamp_ns is not None else time.monotonic_ns()
            self.recorder.events.append((timestamp_ns, self.recorder.tick_index, name))

    def skip(self, reason):
        if self.reason is not None:
            return
        assert self.tick is not None
        self.tick["skip_reason"] = reason
        if self.phase == "HOLD":
            self.tick["phase"], self.tick["generation"] = self.phase, self.generation

    def submit_target(
        self, command, arm_expires_ns, request=None,
        *, submit_by_ns=None, origin=None, state=None,
    ):
        recorder = self.recorder

        def failed(event):
            event.update(source=request.source if request else "hold", tick=recorder.tick_index if recorder else -1)
            if request:
                event.update(
                    mapping=request.mapping,
                    request_slot=request.request_slot,
                    action_index=request.action_index,
                    request=commands.target_values(request.values),
                )
            if not recorder:
                logger.error("%s 提交故障：%s", self.session.source, event)
            self.submission_failures.append(event)

        register = partial(recorder.add_command, request=request) if recorder else None
        submit_by_ns = self.tick_deadline() if request and submit_by_ns is None else submit_by_ns
        submission = self.robot.send_action(
            command, arm_expires_ns, submit_by_ns,
            register=register, failed=failed,
            origin=origin, state=state,
        )
        return submission if submission is not None else self.skip("insufficient_budget")

    def activate(self, owner: dagger.Owner) -> None:
        self.waiting_since_ns = None
        if self.phase == owner:
            return
        self.phase, self.recovery = owner, None
        self.generation += 1
        assert self.tick is not None
        self.tick["phase"], self.tick["generation"] = owner, self.generation
        self.event(owner)
        logger.info("控制状态 %s", owner)

    def control_changed(self) -> bool:
        generation = self.generation
        if self.teleoperator:
            self.session.poll_operator()
        return self.generation != generation or self.should_end()

    def begin_hold(self, desired: dagger.Owner | None, *, event):
        if (self.phase == "HOLD" and self.desired == desired) or self.should_end():
            return
        self.event(event)
        needs_braking = self.phase != "HOLD" or self.recovery is None

        self.ik_reference = self.waiting_since_ns = None
        self.teleoperator.clear()
        if isinstance(self.clock, ActionChunkScheduler):
            self.clock.invalidate()

        self.generation += 1
        self.phase, self.desired, self.new_segment = "HOLD", desired, True
        self.recovery = None if needs_braking else VRRecovery(self.robot, self.teleoperator)

        if desired is None:
            logger.warning("人工跟随暂停。保持稳定后按 V 接管，或按 S 结束。")
        if needs_braking and self.clock.started_ns is not None:
            self.refresh_hold()

    def refresh_hold(self):
        if self.recovery is not None and (time.monotonic_ns() < self.next_arm_hold_ns or self.robot.arm_hold_pending):
            return

        self.check_motion()
        self.robot.require_feedback()
        lease_ns = int(self.teleoperator.config.target_max_age_s * 1e9) if self.demo else commands.COMMAND_LEASE_NS
        submission = self.submit_target(commands.ARM_HOLD, time.monotonic_ns() + lease_ns)
        self.next_arm_hold_ns: int = submission.arm_published_ns + lease_ns // 2

        if self.recovery is None:
            if self.runtime.hand.enabled:
                confirmed_ns = self.robot.hand.hold(deadline_ns=submission.submit_by_ns, check_abort=self.check_motion)
                self.event("hand_hold", confirmed_ns)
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

        if self.recorder and self.reason in NORMAL_ENDINGS:
            self.recorder.mark_stop_before_submission()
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
        # 收尾失败也要记为失败，保留首次停止的时间和操作原因。
        self.reason = "preparation_failed" if preparing and not self.demo else "failed"

    def _stop_control(self) -> None:
        # 停机回执属于本轮，停机失败也要冻结录制。
        hand, cleanup = self.robot.hand, partial(self.motion.cleanup, self.errors)
        prev_hold = hand and hand.last_hold
        cleanup("stop", self.robot.stop)
        if self.recorder:
            cleanup("recording_seal", self.recorder.seal, self.submission_failures)

        if hand:
            reused = prev_hold is hand.last_hold and not (self.motion.estop_request or self.motion.hand_safety.fault)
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
                self.model.collect(service)
                reject_if(closing and self.model.request is not None, "prediction unfinished at shutdown", TimeoutError)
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
            "termination_reason": self.reason,
            "termination_details": self.termination_details,
            "hand_hold": self.hand_hold,
            "submission_failures": self.submission_failures,
            "overcurrent_count": self.overcurrent_count,
        }

    def report(self):
        raw = self.recorder and self.recorder.raw
        report = self.summary()
        report.update(
            index=self.index,
            started_utc=self.started_utc,
            duration_s=self.duration_s,
            tactile_calibration=self.tactile_calibration,
            discard_requested=self.save_recording is False,
            raw=raw,
            errors=[error_detail(*error) for error in self.errors],
        )
        if self.submission_failures and raw and raw["status"] == "published":
            report["submission_failures"] = [
                {"command_id": failure["command_id"], "episode": f'{raw["path"]}/episode.json'}
                for failure in self.submission_failures
            ]
        return report
