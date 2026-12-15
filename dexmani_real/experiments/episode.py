"""单轮共用的观测准入、控制时限、提交记录和安全收尾。"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Literal

from dexmani_real.data.recorder import CollectionSource, EpisodeRecorder
from dexmani_real.robot.commands import CommandSubmission, RobotCommand, TargetDeadline
from dexmani_real.sensors.observation import Observation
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
        self.deadline_ns: int | None = None
        self.target_deadline = TargetDeadline()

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
                self.robot.stop()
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
            self.recorder = EpisodeRecorder(session.recording_dir, control_hz=control_hz, hand=self.robot.hand)
            self.recorder.start(
                task_label=task,
                collection_source=self.collection_source,
                episode_index=index,
                camera_snapshot=session.camera_snapshot,
                effective_parameters=session.effective_parameters,
            )
            if self.wait_for_observation(after_ns=time.monotonic_ns()) is None:
                return None

        # prepare_streaming 在切换前及等待期间均检查按键与设备。
        self.robot.prepare_streaming(self.epoch, poll_operator=poll_operator)
        if self.wait_for_observation() is None:
            return None
        with self.motion.lock:
            if not self.motion.streaming_allowed(self.epoch):
                return None
            started_ns = time.monotonic_ns()
        if session.max_duration_s is not None:
            self.deadline_ns = started_ns + int(session.max_duration_s * 1e9)
        return started_ns

    def duration_expired(self, now_ns: int | None = None) -> bool:
        if self.deadline_ns is None or self.finished:
            return False
        if (time.monotonic_ns() if now_ns is None else now_ns) < self.deadline_ns:
            return False
        self.stop(self.duration_detail, reason="duration_complete")
        return True

    def vr_deadline(self, control_ns: int) -> int | None:
        """示教和接管都从原控制拍起算，求解和读取反馈消耗同一份时间。"""
        expires_ns = control_ns + int(self.teleoperator.config.target_max_age_s * 1e9)
        if time.monotonic_ns() >= self.target_deadline.limit(expires_ns):
            self.stop("target_expired")
            return None
        return expires_ns

    def submit_target(
        self, command: RobotCommand, expires_ns: int, *, submit_by_ns: int | None = None
    ) -> CommandSubmission:
        """策略、VR 和保持共享同一个提交边界。部分提交只记故障，不推进目标期限。"""
        deadline = self.target_deadline.limit(expires_ns)
        if submit_by_ns is not None:
            deadline = min(deadline, submit_by_ns)
        submission = self.robot.send_action(
            command, expires_ns=deadline, arm_expires_ns=expires_ns, on_failure=self.record_submission_failure
        )
        self.target_deadline.expires_ns = submission.arm_expires_ns
        return submission

    def record_submission_failure(self, event: dict) -> None:
        """未确认的请求只能进入故障记录。启用录制时交给录制器持久化。"""
        if self.recorder is not None:
            self.recorder.submission_failures.append(event)
        else:
            self.submission_failures.append(event)
            logger.error("%s 提交故障：%s", self.collection_source, event)

    def record_frame(self, row, submission) -> bool:
        """只入队一次。写盘队列满时保留已有数据并立即停止本轮。"""
        if self.recorder is not None and (issue := self.recorder.append(row, submission)):
            self.stop(issue)
            return False
        return True

    def commit_teleop_action(self, row, submission, target) -> bool:
        """示教和接管都先保存提交事实，再更新映射。"""
        if not self.record_frame(row, submission):
            return False
        self.teleoperator.commit(submission, target)
        return True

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

    def _request_recording_finish(self, *, closing: bool) -> bool:
        """退出可打断段间等待。重入时只继续原来的请求，不更新原因、CRC 或期限。"""
        with self.motion.lock:
            if not closing and not self.motion.accepts_operations:
                return False
            save = self.decide_recording(save=True)
        if self.recorder is not None and not self.recorder.finish_requested:
            self.recorder.request_finish(save=save, reason=self.reason)
        return True

    def finish_recording(self) -> bool:
        """段间轮询仍服务按键和反馈。退出或急停时让会话先关闭设备。"""
        if not self.service_between_episodes() or not self._request_recording_finish(closing=False):
            return False
        if self.recorder is None:
            return True
        while (result := self.recorder.poll_finish()) is None:
            time.sleep(0.005)
            if not self.service_between_episodes():
                return False
        if result.error is not None:
            self.fail("recording_finalize", result.error)
            raise result.error
        return True

    def close_recording(self, errors):
        """设备已关闭。等待写盘被中断时，沿用原决定和期限继续收尾。"""
        recorder = self.recorder
        if recorder is None:
            return
        while True:
            try:
                self._request_recording_finish(closing=True)
                result = recorder.wait_finish()
                break
            except KeyboardInterrupt as exc:
                self.motion.record_error(errors, "recording_wait", exc)
            except BaseException as exc:  # noqa: BLE001 — 收尾失败归属最后一轮。
                self.fail("recording_finalize", exc)
                return
        if result.error is not None:
            self.fail("recording_finalize", result.error)
        for stage, error in result.secondary_errors:
            self.fail(stage, error)

    @abstractmethod
    def stop(self, detail: str, *, reason: EndReason = "cancelled") -> None: ...
