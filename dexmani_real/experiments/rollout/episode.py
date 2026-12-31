import time
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Literal
import numpy as np
from dexmani_real.actions import ActionRequest
from dexmani_real.datasets.raw.recorder import EpisodeRecorder
from dexmani_real.datasets.raw.schema import NORMAL_ENDINGS
from dexmani_real.experiments.rollout import expert, policy
from dexmani_real.kinematics import IKReferenceError
from dexmani_real.kinematics.robot_model import HandTargetRejected, arm_reference_from_feedback
from dexmani_real.observations import snapshot as obs
from dexmani_real.policies.action_chunking import ActionChunkScheduler, ControlClock, WindowEnded
from dexmani_real.robots import commands
from dexmani_real.robots.errors import FeedbackUnavailable, OperationCancelled
from dexmani_real.robots.xhand.tactile_calibration import TactileCalibration
from dexmani_real.teleop.retargeting.wrist import StartPoseRejected
from dexmani_real.teleop.tracking import VRRecovery
from dexmani_real.utils import INITIAL_STATE_TIMEOUT_S, SERVICE_POLL_S, logger, reject_if, require, utc_now

if TYPE_CHECKING:
    from dexmani_real.kinematics.differential_ik import IKReference, IKStep

Owner = Literal["POLICY", "EXPERT"]
ControlPhase = Literal["HOLD", Owner]
EndReason = Literal["cancelled", "operator", "quit", "estop", "failed", "duration_complete"]

class Trial:
    """epoch 标识本轮操作，generation 隔离轮内切换控制权前后的观测和预测。"""

    def __init__(self, session, epoch: int, index: int, *, calibration: TactileCalibration | None):
        self.session = session
        self.epoch, self.index = epoch, index
        self.demo = session.demo
        self.teleoperator = session.teleoperator

        self.robot = session.robot
        self.runtime = session.runtime
        self.motion = session.motion
        self.targets = self.robot.targets
        self.model, self.inputs = session.model, session.inputs

        self.recorder: EpisodeRecorder | None = None
        self.save_recording: bool | None = None
        self.errors: list[tuple[str, BaseException]] = []
        self.submission_failures: list[dict] = []

        self._hold_attempts: list[tuple[int, commands.HandHold]] = []
        self.hand_hold: commands.HandHold | None = None

        self.reason: str | None = None
        self.termination_details: str | None = None
        self.deadline_ns: int | None = None
        self.started_utc: str | None = None
        self.duration_s = 0.0
        self.play_start_sound = self.demo
        self.overcurrent_count = 0
        self.calibration = calibration

        channels = session.sensors.channels
        self.streams = {
            "arm": self.robot.arm.io.feedback,
            "hand": self.robot.hand.io.feedback,
        }
        for name in ("camera", "vr", "cloud"):
            if (stream := getattr(channels, name)) is not None:
                self.streams[name] = stream
        self.hoi = channels if channels.cloud is not None else None
        self.tick: np.ndarray | None = None

        self.generation = 0
        self.new_segment = False

        if self.teleoperator:
            self.teleoperator.clear()
        self.ik_reference: IKReference | None = None
        self.waiting_since_ns: int | None = None

        self._warning_start = (
            self.robot.hand.io.warnings.latest_sequence if not self.demo or session.record else None
        )

        self.clock = ControlClock(session.period_ns)
        self.scheduler = None if self.demo else ActionChunkScheduler(
            self.clock, self.runtime, self.inputs.info, self.targets,
        )

        # 交接时先保持 HOLD，首条动作完整提交后才转移控制权。
        self.phase: ControlPhase = "EXPERT" if self.demo else "POLICY"
        self.desired: Owner | None = self.phase
        self.recovery: VRRecovery | None = None

    def run(self) -> None:
        try:
            self.prepare()
            while self.reason is None:
                delay_s = max(0, self.clock.next_step_ns - time.monotonic_ns()) / 1e9
                if self.service_control(min(SERVICE_POLL_S, delay_s)):
                    self.run_control_tick()

        except OperationCancelled as exc:
            self.robot.check_health()
            self.session.poll_operator()
            self.stop(str(exc))
        except BaseException as exc:
            self.fail("control", exc)
            raise
        finally:
            self.motion.stop_signal.set()
            self.motion.hand_safety.warn_since_ns.value = 0
            self._stop_control()

        if self.errors:
            raise self.errors[0][1]

    def prepare(self) -> None:
        session, runtime = self.session, self.runtime

        self._poll_preparation()
        self.robot.stop(register=self.register_hand_hold)

        if self.hoi:
            self.hoi.request_hoi(active=True)

        timeout_s = runtime.execution.hoi_start_timeout_s if self.hoi else INITIAL_STATE_TIMEOUT_S
        observation = self.wait_for_observation(timeout=timeout_s)

        if not self.demo:
            self.model.prepare_episode(self.inputs, observation.aligned, service=self._poll_preparation)
            self._poll_preparation()

        if session.recording_dir:
            self.recorder = EpisodeRecorder(
                session.recording_dir,
                control_hz=session.control_hz,
                arm_results=self.robot.arm.io.results,
            )
            camera = session.camera_snapshot if session.record == "rgbd" else None
            self.recorder.start(
                self.streams, session.metadata,
                camera_snapshot=camera,
                hand=self.robot.hand,
                calibration=self.calibration,
                episode_index=None if self.demo else self.index,
            )
            self.wait_for_observation(after_ns=time.monotonic_ns())

        self.robot.prepare_streaming(
            self.epoch,
            period_ns=self.clock.dt_ns,
            service=self._poll_preparation,
        )
        self.wait_for_observation()

        with self.motion.lock:
            self.check_motion()
            self.clock.started_ns = now_ns = time.monotonic_ns()
            self.motion.hand_safety.warn_since_ns.value = now_ns

        if runtime.run.max_duration_s != "none":
            self.deadline_ns = now_ns + int(runtime.run.max_duration_s * 1e9)
        self.started_utc = utc_now()

    def _poll_preparation(self) -> None:
        self.session.poll_operator()
        self.robot.service_feedback()
        self.motion.hand_safety.require_ready()
        require(self.motion.operation_current(self.epoch), "preparation cancelled", OperationCancelled)

    def wait_for_observation(
        self,
        *,
        after_ns: int = 0,
        timeout: float = INITIAL_STATE_TIMEOUT_S,
    ) -> obs.Observation:
        """准备设备和模型期间反馈可能过期，开始控制前须重新核对。"""
        deadline_ns = time.monotonic_ns() + int(timeout * 1e9)
        while True:
            self._poll_preparation()
            tick = obs.capture_tick(self.streams)
            if self.demo:
                observation = obs.read_vr_observation(self.streams, self.robot, tick=tick)
            else:
                observation = self.inputs.get_observation(
                    self.hoi, self.robot, self.streams,
                    tick=tick,
                    payload=not self.model.warmed_up,
                    service=self._poll_preparation,
                )

            self.robot.service_feedback(observation)
            issue = self._initial_issue(observation, tick, after_ns)
            reject_if(
                time.monotonic_ns() >= deadline_ns,
                issue or "initial_observation_timeout",
                FeedbackUnavailable,
            )
            if issue:
                time.sleep(SERVICE_POLL_S)
                continue

            if not self.demo:
                arm_reference_from_feedback(
                    observation.arm["qpos"], self.robot.arm_lower, self.robot.arm_upper,
                )
            return observation

    def _initial_issue(self, observation: obs.Observation, tick: np.ndarray, after_ns: int) -> str | None:
        if issue := self.robot.feedback_issue(observation):
            return issue

        if self.session.record == "rgbd":
            sequence = int(tick["camera_sequence"])
            frame = (
                self.streams["camera"].read_sequence(sequence, fields=("timestamp_ns",))
                if sequence else None
            )
            if issue := obs.source_issue("camera_source", frame, self.runtime.camera.max_frame_age_s):
                return issue

        issue = self.teleoperator.packet_issue(observation) if self.demo else observation.alignment_issue()
        if not issue and not observation.sampled_since(after_ns):
            return "initial_joint_feedback_unavailable"
        return issue

    def service_control(self, timeout: float = 0, *, generation: int | None = None) -> bool:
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

    def run_control_tick(self) -> None:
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
                # 拍间也要跟踪传感器时效和停稳状态。
                if self.desired == "POLICY":
                    policy.check_tracking(self)
                if in_hold and self.desired is not None and not self.robot.arm_hold_pending:
                    self.observe_recovery()
                return

            self.open_tick(skipped)
            if in_hold and self.robot.arm_hold_pending:
                return self.skip("arm_hold_pending")
            if self.desired is None:
                return self.skip("expert_paused")

            if self.desired == "EXPERT":
                return expert.run_expert_tick(self)

            if self.phase == "POLICY":
                self.start_policy_wait()

            prior_submission = self.targets.last
            policy.run_policy_tick(self, skipped)
        except (StartPoseRejected, IKReferenceError, HandTargetRejected, WindowEnded) as exc:
            return self.stop(str(exc))

        # 策略本拍没有提交新目标时，旧目标必须能覆盖下拍的联合提交。
        no_new_target = (
            self.phase == "POLICY"
            and self.targets.last is prior_submission
            and not self.motion.stop_signal.is_set()
        )
        next_submit_by_ns = clock.next_step_ns + self.runtime.hand.submission_budget_ns
        if no_new_target and not self.should_end() and self.targets.expired(next_submit_by_ns):
            self.stop("handoff_missed")

    def open_tick(self, skipped: int) -> None:
        planned_ns = self.clock.slot_time(self.clock.last_slot)
        previous = self.tick
        tick = obs.capture_tick(self.streams, planned_ns, self.phase)
        tick["slot"], tick["generation"] = self.clock.last_slot, self.generation

        # 切段后，HOI 跟踪不能再引用上一段已可见的相机帧。
        if self.new_segment:
            first_seq = int(previous["camera_sequence"]) + 1 if previous is not None else 0
            tick["camera_floor"] = max(int(tick["camera_sequence"]), first_seq)
            self.new_segment = False
        elif previous is not None:
            tick["camera_floor"] = previous["camera_floor"]

        self.tick = tick
        if skipped and self.scheduler:
            self.scheduler.invalidate()

        if self.recorder:
            self.recorder.ticks.append(tick)

    def tick_deadline(self, extra_ns: int | None = None) -> int:
        deadlines = self.clock.next_step_ns, self.deadline_ns, extra_ns
        return self.targets.limit(min(deadline for deadline in deadlines if deadline is not None))

    def should_end(self) -> bool:
        now_ns = time.monotonic_ns()
        if self.deadline_ns is not None and now_ns >= self.deadline_ns:
            self.stop("duration_timeout", reason="duration_complete")
        elif self.clock.started_ns is not None and self.targets.expired(now_ns):
            self.stop("target_expired")
        return self.reason is not None

    def check_motion(self) -> None:
        if self.recorder:
            self.recorder.check_accepting()
        if self.teleoperator:
            self.session.sensors.check()
        if not self.motion.streaming_allowed(self.epoch):
            self.robot.check_motion_allowed()
            raise OperationCancelled("operation cancelled")

    def event(self, name: str, stamp_ns: int | None = None) -> None:
        if self.recorder:
            timestamp_ns = stamp_ns if stamp_ns is not None else time.monotonic_ns()
            self.recorder.events.append((timestamp_ns, self.recorder.tick_index, name))

    def skip(self, reason: str) -> None:
        if self.reason is not None:
            return
        assert self.tick is not None
        self.tick["skip_reason"] = reason
        if self.phase == "HOLD":
            self.tick["phase"], self.tick["generation"] = self.phase, self.generation

    def submit_target(
        self, command: commands.RobotCommand,
        arm_expires_ns: int,
        request: ActionRequest | None = None,
        *, submit_by_ns: int | None,
        ik_step: "IKStep | None" = None,
        origin: commands.RobotState | None = None,
        state: commands.RobotState | None = None,
    ):
        recorder = self.recorder

        def record_failure(event: dict) -> None:
            event.update(
                source=request.source if request else "hold",
                tick=recorder.tick_index if recorder else -1,
            )
            if request:
                event.update(
                    mapping=request.mapping,
                    request_slot=request.request_slot,
                    action_index=request.action_index,
                    request=commands.target_values(request.values),
                )
            self._record_failure(event)

        register = partial(recorder.add_command, request=request) if recorder else None
        submission = self.robot.send_action(
            command,
            arm_expires_ns=arm_expires_ns,
            submit_by_ns=submit_by_ns,
            register=register,
            failed=record_failure,
            origin=origin,
            state=state,
            ik_tracking_limit_rad=(
                self.session.solver.limits.max_tracking_error if ik_step is not None else None
            ),
        )
        if submission is None:
            return self.skip("insufficient_budget")

        # 专家和末端策略都只能从本段完整提交的目标继续求解。
        self.ik_reference = ik_step.commit(submission) if ik_step is not None else None
        return submission

    def _record_failure(self, event: dict) -> None:
        self.submission_failures.append(event)
        if not self.recorder:
            logger.error("%s 提交故障：%s", self.session.source, event)

    def control_changed(self) -> bool:
        generation = self.generation
        if self.teleoperator:
            self.session.poll_operator()
        return self.generation != generation or self.should_end()

    def handle_intervention(self, signals: Sequence[str]) -> None:
        if not self.teleoperator or self.reason:
            return

        if "space" in signals and self.desired == "EXPERT":
            self.begin_hold(None, event="clutch")
        elif (
            "v" in signals
            and self.clock.started_ns is not None
            and not self.motion.stop_signal.is_set()
            and (not self.demo or self.desired is None)
        ):
            self.begin_hold("POLICY" if self.desired == "EXPERT" else "EXPERT", event="vr_operator_v")

    def begin_hold(self, desired: Owner | None, *, event: str) -> None:
        if (self.phase == "HOLD" and self.desired == desired) or self.should_end():
            return

        self.event(event)
        self.ik_reference = None
        self.waiting_since_ns = None
        self.teleoperator.clear()
        if self.scheduler:
            self.scheduler.invalidate()

        self.generation += 1
        self.phase, self.desired = "HOLD", desired
        self.new_segment = True
        if self.recovery is not None:
            # 已在保持时切换接管方，只重置停稳观测窗口。
            self.recovery = VRRecovery(self.robot, self.teleoperator)

        if desired is None:
            logger.warning("人工跟随暂停。保持稳定后按 V 接管，或按 S 结束。")
        if self.recovery is None and self.clock.started_ns is not None:
            self.refresh_hold()

    def refresh_hold(self) -> None:
        if self.recovery is not None and (
            time.monotonic_ns() < self.next_arm_hold_ns or self.robot.arm_hold_pending
        ):
            return

        self.check_motion()
        self.robot.require_feedback()

        lease_ns = (
            int(self.teleoperator.config.target_max_age_s * 1e9) if self.demo else commands.COMMAND_LEASE_NS
        )
        submission = self.submit_target(
            commands.ARM_HOLD,
            arm_expires_ns=time.monotonic_ns() + lease_ns,
            submit_by_ns=None,
        )
        self.next_arm_hold_ns: int = submission.arm_published_ns + lease_ns // 2

        if self.recovery is None:
            confirmed_ns = self.robot.hand.hold(
                deadline_ns=submission.submit_by_ns,
                check_abort=self.check_motion,
                register=self.register_hand_hold,
            )
            self.event("hand_hold", confirmed_ns)
            self.recovery = VRRecovery(self.robot, self.teleoperator)

    def register_hand_hold(self, hold: commands.HandHold) -> None:
        # 先登记请求，异常中断时也能区分已下发和已确认。
        recorder = self.recorder
        self._hold_attempts.append((recorder.tick_index if recorder else -1, hold))
        if recorder:
            recorder.add_command(hold)

    def observe_recovery(self, row: commands.RobotState | None = None) -> commands.RobotState | None:
        """交还策略时从停稳后的首拍计时。若再次移动，作废预测但保留超时起点。"""
        assert self.recovery is not None
        state = self.recovery.observe(row)
        if self.desired == "POLICY":
            assert self.scheduler is not None
            if state is None and self.scheduler.history:
                self.scheduler.invalidate()
            elif state is not None and row is not None:
                self.start_policy_wait()
        return state

    def start_policy_wait(self) -> None:
        if self.waiting_since_ns is None:
            self.waiting_since_ns = time.monotonic_ns()

    def activate(self, owner: Owner) -> None:
        self.waiting_since_ns = None
        if self.phase == owner:
            return

        self.phase = owner
        self.recovery = None
        self.generation += 1
        assert self.tick is not None
        self.tick["phase"], self.tick["generation"] = owner, self.generation
        self.event(owner)
        logger.info("控制状态 %s", owner)

    def stop(self, detail: str, *, reason: EndReason = "cancelled") -> None:
        if self.reason is not None:
            return

        ended_ns = time.monotonic_ns()
        self.motion.stop_signal.set()
        started_ns = self.clock.started_ns
        self.reason = reason
        if started_ns is not None:
            self.duration_s = (ended_ns - started_ns) / 1e9
        elif not self.demo:
            self.reason = "preparation_failed" if reason == "failed" else "start_cancelled"
        self.termination_details = detail

        if self.recorder and self.reason in NORMAL_ENDINGS:
            self.recorder.mark_stop_before_submission()
        logger.info("第 %s 轮结束 %s (%s)", self.index, self.reason, detail)
        if self.scheduler:
            self.scheduler.invalidate()
        if self.hoi:
            self.hoi.request_hoi(active=False)

    def fail(self, stage: str, error: BaseException) -> None:
        preparing = self.clock.started_ns is None
        if preparing and stage in ("control", "prediction"):
            stage = "preparation"
        self.motion.record_error(self.errors, stage, error)
        if self.reason is None:
            self.motion.cleanup(self.errors, "episode_stop", self.stop, stage, reason="failed")

        # 收尾失败也要记为失败，保留首次停止的时间和操作原因。
        self.reason = "preparation_failed" if preparing and not self.demo else "failed"

    def _stop_control(self) -> None:
        # 停机回执属于本轮，停机失败也要冻结录制。
        cleanup = partial(self.motion.cleanup, self.errors)

        cleanup("stop", self.robot.stop, register=self.register_hand_hold)
        for tick, hold in self._hold_attempts:
            # 后续位置写入会作废此前的保持，摘要只引用停机时仍有效的请求。
            if hold is self.robot.hand.last_hold:
                self.hand_hold = hold
            if hold.hand_confirmed_ns is None:
                event = dict(
                    hold.hand_details(hold.hand_target),
                    source="hold",
                    stage="hand_hold",
                    tick=tick,
                )
                self._record_failure(event)

        if self.recorder:
            cleanup("recording_seal", self.recorder.seal, self.submission_failures)

        if self._warning_start is not None:
            hand = self.robot.hand
            self.overcurrent_count = hand.io.warnings.latest_sequence - self._warning_start

    def service_between_episodes(self) -> bool:
        # 操作员轮询可能触发退出，读取反馈前须复查。
        if self.motion.accepts_operations:
            self.session.poll_operator()
        if self.motion.accepts_operations:
            self.robot.service_feedback()
        return self.motion.accepts_operations

    def finalize(self, *, closing: bool = False) -> bool:
        """在途预测仍可能报错，回收后才能确定本轮 Raw 的最终状态。"""
        service = None if closing else self.service_between_episodes
        if self.model is not None:
            try:
                self.model.collect(service)
                reject_if(
                    closing and self.model.request is not None,
                    "prediction unfinished at shutdown",
                    TimeoutError,
                )
            except Exception as exc:  # noqa: BLE001
                self.fail("prediction", exc)
                self.motion.request_quit()

        with self.motion.lock:
            if not closing and not self.motion.accepts_operations:
                return False
            self.save_recording = self.save_recording is not False

        if recorder := self.recorder:
            if not recorder.finish(self.save_recording, self.summary(), service):
                return False
            for stage, error in recorder.errors:
                self.fail(stage, error)
            if recorder.errors and not closing:
                raise recorder.errors[0][1]
        return True

    def summary(self) -> dict:
        hold = self.hand_hold
        return {
            "termination_reason": self.reason,
            "termination_details": self.termination_details,
            "error_stages": [stage for stage, _ in self.errors],
            "hand_hold": hold and {
                "request_id": hold.hand_request_id,
                "attempt_ns": hold.attempt_ns,
                "confirmed_ns": hold.hand_confirmed_ns,
                "code": hold.hand_write.return_code if hold.hand_write else None,
                "hand_submission_unknown": hold.hand_submission_unknown,
            },
            "submission_failures": self.submission_failures,
            "overcurrent_count": self.overcurrent_count,
        }
