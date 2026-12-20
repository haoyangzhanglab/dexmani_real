"""单轮共用的观测准入、控制时限、提交记录和安全收尾。"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Literal

from dexmani_real.runtime.observation import Observation
from dexmani_real.runtime.record import EpisodeRecorder
from dexmani_real.storage.schema import CollectionSource
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S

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
            with self.motion.cleanup_stage(self.errors, "stop"):
                self.robot.stop(mode="standby")
            for event in self.submission_failures:
                if published := event.get("arm_published_ns"):
                    event["arm_taken_ns"] = self.robot.arm_goal_takes.get(published)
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
    def initial_observation(
        self, after_ns: int | None, *, include_payloads: bool
    ) -> tuple[Observation, str | None] | None: ...

    def wait_for_observation(
        self, *, after_ns: int | None = None, timeout_s: float = INITIAL_STATE_TIMEOUT_S, include_payloads: bool = False
    ) -> Observation | None:
        """采样也计入准备时限。取消立即返回，缺失或过期的来源等下一帧。"""
        deadline_ns = time.monotonic_ns() + int(timeout_s * 1e9)
        while (sample := self.initial_observation(after_ns, include_payloads=include_payloads)) is not None:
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
                task_label=task,
                collection_source=self.collection_source,
                episode_index=index,
                camera_snapshot=session.camera_snapshot if session.record_rgbd else None,
                hand_enabled=self.runtime.hand.enabled,
                effective_parameters={
                    **session.effective_parameters,
                    **(
                        {
                            "tactile_reset": self.robot.hand.tactile_reset_metadata,
                            "tactile_calibration": self.robot.hand.tactile_calibration_metadata,
                        }
                        if self.robot.hand is not None
                        else {}
                    ),
                },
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

    def control_deadline(self, until_ns: int, *, reserve_hand: bool = False) -> int:
        """等待受旧目标和本轮时限约束。只有本拍可能发手部指令时才预留收发时间。"""
        deadline = self.targets.limit(until_ns)
        if self.deadline_ns is not None:
            deadline = min(deadline, self.deadline_ns)
        if reserve_hand and self.runtime.hand.enabled:
            deadline -= self.runtime.hand.submission_budget_ns
        return deadline

    def duration_expired(self, now_ns: int | None = None) -> bool:
        if self.deadline_ns is None or self.finished:
            return False
        if (time.monotonic_ns() if now_ns is None else now_ns) < self.deadline_ns:
            return False
        self.stop(self.duration_detail, reason="duration_complete")
        return True

    def vr_expiry_ns(self, control_ns: int, vr: dict | None = None) -> int:
        """跟踪从最早 VR 分量或控制拍起算。制动独立使用控制拍，不依赖 VR 恢复。"""
        config = self.teleoperator.config
        expires_ns = control_ns + int(config.target_max_age_s * 1e9)
        if vr is not None:
            expires_ns = min(expires_ns, vr["recv_ts_ns"] + config.vr_lifetime_ns)
        return expires_ns

    def vr_deadline(self, control_ns: int, vr: dict | None) -> int | None:
        expires_ns = self.vr_expiry_ns(control_ns, vr)
        now = time.monotonic_ns()
        submit_by = self.targets.limit(expires_ns)
        if now >= submit_by:
            self.stop("target_expired")
            return None
        if vr is not None and now + self.teleoperator.renewal_ns >= expires_ns:
            return None
        return expires_ns

    def vr_target_expiring(self) -> bool:
        """再等一拍仍须能在旧目标到期前完成臂手联合提交。"""
        return self.targets.expired(time.monotonic_ns() + self.teleoperator.renewal_ns)

    def wait_vr(self, row: Observation, *, continuous: bool) -> bool:
        """短暂等包只录观测，超时或错位断段。若旧目标撑不到下一拍则须制动。"""
        if self.vr_target_expiring():
            return False
        if continuous:
            self.record_frame(row, None)
        else:
            self.mark_gap()
        return True

    def hand_interrupted(self, since_ns: int | None) -> bool:
        """跟踪看上次提交使用的反馈，其他阶段看启动或保持确认时间。"""
        last = self.targets.last
        if last is not None and not last.command.arm_hold:
            since_ns = last.hand_feedback_timestamp_ns
        return self.robot.hand_feedback_pending or (
            since_ns is not None and self.robot.hand_feedback_after_ns > since_ns
        )

    def check_recording(self) -> None:
        if self.recorder is not None:
            self.recorder.check_accepting()

    def submit_target(self, command, *, source="teleop", **kwargs):
        def failed(event):
            event["source"] = "hold" if event["arm_hold"] else source
            self.submission_failures.append(event)

        return self.robot.send_action(command, on_failure=failed, **kwargs)

    def mark_gap(self) -> None:
        """重复标记只会使下一次完整提交另起一段。"""
        if self.recorder is not None:
            self.recorder.pending_segment_start = True

    def record_frame(self, row, submission, *, resend: bool = False, hand_mapping: str | None = None) -> bool:
        """只入队一次。写盘队列满时保留已有数据并立即停止本轮。"""
        if self.recorder is None:
            return True
        if issue := self.recorder.append(row, submission, resend=resend, hand_mapping=hand_mapping):
            self.stop(issue)
            return False
        return True

    def commit_vr_action(self, row, submission, target):
        """只用完整提交更新录制和遥操作参考。普通示教拒解时可重发上一目标。"""
        if self.record_frame(row, submission, resend=target.command is None, hand_mapping=target.anchor_mode):
            self.teleoperator.commit(submission, target)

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
            arm_goal_takes=self.robot.arm_goal_takes,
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
