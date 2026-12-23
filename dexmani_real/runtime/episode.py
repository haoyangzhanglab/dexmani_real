"""单轮共用的观测准入、控制时限、提交记录和安全收尾。"""

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict
from typing import Literal

import numpy as np

from dexmani_real.data.raw.recorder import EpisodeRecorder
from dexmani_real.data.raw.schema import CollectionSource, RecordedCommand
from dexmani_real.devices.commands import CommandSubmission, RobotCommand
from dexmani_real.devices.hand.feedback import WarningSummary
from dexmani_real.devices.state import RobotState
from dexmani_real.runtime.observation import Observation
from dexmani_real.runtime.streams import capture_tick, sample_streams
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S, tick_gap

logger = logging.getLogger(__name__)
EndReason = Literal["cancelled", "operator", "quit", "estop", "failed", "duration_complete"]


class Episode(ABC):
    """每轮借用会话的设备和控制器，独立持有录制和故障记录。"""

    collection_source: CollectionSource
    duration_detail = "duration_timeout"
    observation_timeout_reason: EndReason = "cancelled"

    def __init__(self, session, epoch: int):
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
        self.streams = sample_streams(self.robot, self.channels)
        self.warning_summary = None
        self.hand_hold = None
        if self.runtime.hand.enabled and self.robot.hand is not None:
            self.warning_summary = WarningSummary()
            self._warning_cursor = self.robot.hand.io.warnings.latest_sequence
        self.tick: np.ndarray | None = None
        self.gap_pending = False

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
            hand = self.robot.hand
            previous_hold = hand.last_hold if hand is not None else None
            with self.motion.cleanup_stage(self.errors, "stop"):
                self.robot.stop(mode="standby")
            end = self.recorder.seal() if self.recorder is not None else {}
            if hand is not None:
                reused = previous_hold is hand.last_hold and not (
                    self.motion.estop_request or self.motion.hand_safety.fault
                )
                self.hand_hold = hand.hold_summary(reused=reused)
                self._collect_warnings(end.get("overcurrent"))
            for event in self.submission_failures:
                event.update(self.robot.arm_receipts.get(event["command_id"], {}))
                if self.recorder is None:
                    logger.error("%s 提交故障：%s", self.collection_source, event)
            if self.teleoperator is not None:
                with self.motion.cleanup_stage(self.errors, "control_reset"):
                    self.teleoperator.clear()
        if self.errors:
            stage, error = self.errors[0]
            self.fail(stage, error)
            raise error

    @abstractmethod
    def run_control(self) -> None: ...

    def fail(self, stage: str, error: BaseException) -> None:
        """在等待设备停止前锁存中断。已结束的试次也可升级为失败。"""
        self.motion.record_error(self.errors, stage, error)
        with self.motion.cleanup_stage(self.errors, "episode_stop"):
            self.stop(stage, reason="failed")

    @abstractmethod
    def initial_observation(self, after_ns: int | None) -> tuple[Observation, str | None] | None: ...

    def wait_for_observation(
        self, *, after_ns: int | None = None, timeout_s: float = INITIAL_STATE_TIMEOUT_S
    ) -> Observation | None:
        """采样也计入准备时限。取消立即返回，缺失或过期的来源等下一帧。"""
        deadline_ns = time.monotonic_ns() + int(timeout_s * 1e9)
        while (sample := self.initial_observation(after_ns)) is not None:
            row, issue = sample
            if time.monotonic_ns() >= deadline_ns:
                detail = issue or "initial_observation_timeout"
                self.stop(detail, reason=self.observation_timeout_reason)
                logger.warning("本轮未开始：%s；等待停止与收尾。", detail)
                return None
            if issue is None:
                return row
            time.sleep(0.005)
        return None

    def begin_control(self, task, *, control_hz, poll_operator, index=None) -> int | None:
        """先开启可选录制，再切换设备。每个阻塞阶段之后都等新鲜反馈，最后才启动试次时钟。"""
        session = self.session
        if session.recording_dir is not None:
            # 先交给本轮持有，启动被中断时仍能收尾。
            self.recorder = EpisodeRecorder(session.recording_dir, control_hz=control_hz)
            self.recorder.start(
                streams=self.streams,
                task_label=task,
                collection_source=self.collection_source,
                episode_index=index,
                camera_snapshot=session.camera_snapshot if session.record_rgbd else None,
                hand=self.robot.hand,
                effective_parameters=session.effective_parameters,
            )
            if self.wait_for_observation(after_ns=time.monotonic_ns()) is None:
                return None

        # prepare_streaming 在切换前及等待期间均检查按键与设备。
        self.robot.prepare_streaming(self.epoch, control_hz=control_hz, poll_operator=poll_operator)
        if self.wait_for_observation() is None:
            return None
        with self.motion.lock:
            if not self.motion.streaming_allowed(self.epoch):
                return None
            started_ns = time.monotonic_ns()
        if session.max_duration_s is not None:
            self.deadline_ns = started_ns + int(session.max_duration_s * 1e9)
        return started_ns

    def tick_deadline(self, extra_ns: int | None = None) -> int:
        """本拍结束、试次结束、旧目标到期和预测时效中最早的时刻。"""
        assert self.tick is not None
        deadline = int(self.tick["planned_ns"]) + self.targets.period_ns
        if self.deadline_ns is not None:
            deadline = min(deadline, self.deadline_ns)
        if extra_ns is not None:
            deadline = min(deadline, extra_ns)
        return self.targets.limit(deadline)

    def target_expired(self, now_ns: int | None = None) -> bool:
        if not self.targets.expired(time.monotonic_ns() if now_ns is None else now_ns):
            return False
        self.stop("target_expired")
        return True

    def duration_expired(self, now_ns: int | None = None) -> bool:
        if self.deadline_ns is None or self.finished:
            return False
        if (time.monotonic_ns() if now_ns is None else now_ns) < self.deadline_ns:
            return False
        self.stop(self.duration_detail, reason="duration_complete")
        return True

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

    def _collect_warnings(self, end=None):
        if self.warning_summary is not None:
            stream = self.robot.hand.io.warnings
            self._warning_cursor = self.warning_summary.collect(
                stream, self._warning_cursor, stream.latest_sequence if end is None else end
            )

    def open_tick(self, planned_ns, phase, *, slot=None) -> bool:
        """本拍开始时合并显式中断、跳槽和实际采样间隔。Raw 与策略共用这一处断段。"""
        self._collect_warnings()
        previous = self.tick
        tick = capture_tick(self.streams, planned_ns, phase)
        dt = self.targets.period_ns
        if previous is not None:
            tick["camera_floor"] = previous["camera_floor"]
            elapsed = planned_ns - int(previous["planned_ns"])
            if tick_gap(elapsed, int(tick["control_ns"]) - int(previous["control_ns"]), dt):
                self.mark_gap()
            if slot is None:
                slot = int(previous["slot"]) + elapsed // dt
        broken = self.gap_pending
        if broken:
            tick["camera_floor"] = max(
                int(tick["camera_sequence"]), int(previous["camera_sequence"]) + 1 if previous is not None else 0
            )
            self.gap_pending = False
        tick["slot"] = slot or 0
        tick["generation"] = (int(previous["generation"]) if previous is not None else 0) + int(broken)
        self.tick = tick
        if self.recorder is not None:
            self.recorder.ticks.append(tick)
        return broken

    def event(self, name, stamp_ns=None):
        if self.recorder is not None:
            timestamp = time.monotonic_ns() if stamp_ns is None else stamp_ns
            self.recorder.events.append((timestamp, self.recorder.tick_index, name))

    def mark_gap(self):
        if not self.gap_pending:
            self.event("gap")
            self.gap_pending = True

    def skip(self, reason: str) -> None:
        assert self.tick is not None
        self.tick["skip_reason"] = reason

    def hold_hand(self, *, deadline_ns: int | None, check_abort: Callable[[], None]) -> int | None:
        confirmed = self.robot.hold_hand(deadline_ns=deadline_ns, check_abort=check_abort)
        if confirmed is not None:
            self.event("hand_hold", confirmed)
        return confirmed

    def submit_target(
        self,
        command: RobotCommand,
        *,
        arm_expires_ns: int,
        stream_from: RobotState | None = None,
        initial_state: RobotState | None = None,
        source: Literal["teleop", "expert", "policy", "hold"] = "teleop",
        request: np.ndarray | None = None,
        resend: bool = False,
        mapping: str | None = None,
        request_slot: int = -1,
        action_index: int = -1,
        submit_by_ns: int | None = None,
    ) -> CommandSubmission | None:
        recorder = self.recorder
        tick = recorder.tick_index if recorder else -1
        if command.arm_hold:
            source = "hold"
        else:
            # 制动可在两拍之间发出。跟随目标只属于采样所在的控制拍。
            submit_by_ns = self.tick_deadline(submit_by_ns)
            budget = self.runtime.hand.submission_budget_ns if command.hand_qpos is not None else 0
            if time.monotonic_ns() + budget >= submit_by_ns:
                self.skip("insufficient_budget")
                return None

        def failed(event):
            event.update(source=source, tick=tick)
            self.submission_failures.append(event)

        def record(attempt: CommandSubmission) -> None:
            kind = "arm_hold" if command.arm_hold else "resend" if resend else "new"
            assert recorder is not None
            entry = RecordedCommand(
                tick,
                source,
                kind,
                attempt,
                mapping=mapping,
                request=request,
                request_slot=request_slot,
                action_index=action_index,
            )
            recorder.commands.append(entry)

        submission = self.robot.send_action(
            command,
            submit_by_ns=submit_by_ns,
            on_attempt=record if recorder else None,
            on_failure=failed,
            arm_expires_ns=arm_expires_ns,
            stream_from=stream_from,
            initial_state=initial_state,
        )
        if submission is None:
            self.skip("insufficient_budget")
        elif self.warning_summary is not None and submission.overcurrent:
            self.warning_summary.affected_commands += 1
        return submission

    def service_between_episodes(self) -> bool:
        """写盘和在途推理共用段间服务。退出或急停时先关设备。"""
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
        """段间继续服务设备，退出先停机。首次收尾决定保存或丢弃，后续调用只等待。"""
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
            reason=self.reason,
            submission_failures=self.submission_failures,
            error_stages=[stage for stage, _ in self.errors],
            details=self.termination_details,
            hand_hold=self.hand_hold,
            warning_summary=asdict(self.warning_summary) if self.warning_summary is not None else None,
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

    @abstractmethod
    def stop(self, detail: str, *, reason: EndReason = "cancelled") -> None: ...
