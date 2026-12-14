"""VR 示教和策略评估共用的操作授权、待命按键与录制收尾。"""

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Literal

from dexmani_real.config.real import RealConfig
from dexmani_real.control.homing import HomeConfigurationError, HomePathRejected, home_robot
from dexmani_real.robot.authority import MotionAuthority
from dexmani_real.robot.commands import FeedbackUnavailable, HomeTimeout, OperationCancelled
from dexmani_real.robot.system import Robot
from dexmani_real.runtime.keyboard import Keyboard
from dexmani_real.runtime.lifecycle import close_runtime
from dexmani_real.runtime.observation import Observation
from dexmani_real.runtime.recorder import CollectionSource, EpisodeRecorder
from dexmani_real.sensors.streams import SensorWorkers
from dexmani_real.utils.log import configure_logging
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S

logger = logging.getLogger(__name__)
EndReason = Literal["cancelled", "operator", "quit", "estop", "failed", "duration_complete"]


END_KEYS: tuple[tuple[str, EndReason, str], ...] = (
    ("esc", "estop", "estop"),
    ("q", "quit", "quit"),
    ("d", "operator", "discard"),
    ("s", "operator", "stop"),
    ("c", "operator", "stop"),
)


def terminal_action(keys: Sequence[str]) -> tuple[EndReason, str] | None:
    """按键回调已经请求停止，主线程只选同批最高优先级的结束原因。"""
    for key, reason, detail in END_KEYS:
        if key in keys:
            return reason, detail
    return None


def operator_home(robot, environment, epoch, *, poll_operator=None, audio=None) -> None:
    """待命和点动共用回位授权。仅在确认停机且设备健康时允许继续。"""
    with robot.motion.lock:
        if not robot.motion.operation_current(epoch):
            return
        robot.motion.stop_signal.set()
    if robot.operation_cancelled(epoch, poll_operator):
        return
    logger.info("正在回初始位…")
    if audio is not None:
        audio.play("home")
    try:
        home_robot(robot, environment=environment, cancel_epoch=epoch, poll_operator=poll_operator)
    except (HomeConfigurationError, HomePathRejected, FeedbackUnavailable, HomeTimeout) as exc:
        robot.check_health()
        logger.warning("本次 HOME 未完成：%s", exc)
    except OperationCancelled as exc:
        if not robot.operation_cancelled(epoch):
            raise
        logger.info("HOME 已取消：%s", exc)
    else:
        logger.info("已回初始位。")
        if audio is not None:
            audio.play("home_done")
    if poll_operator is not None:
        robot.check_health()
        poll_operator()


def calibrate_tactile(robot, epoch, poll_operator) -> None:
    if not robot.hand_config.enabled:
        logger.info("T ignored: hand is disabled")
        return
    logger.info("正在校准触觉，请保持五指无接触。可按 S 或 Esc 中断。")
    try:
        robot.calibrate_tactile(cancel_epoch=epoch, poll_operator=poll_operator)
    except OperationCancelled as exc:
        if not robot.operation_cancelled(epoch):
            raise
        logger.info("触觉校准已取消：%s", exc)


class Episode(ABC):
    """每轮借用会话的设备和控制器，独立持有录制和故障记录。"""

    collection_source: CollectionSource
    duration_detail = "duration_timeout"
    observation_timeout_reason: EndReason = "cancelled"

    def __init__(self, session, epoch: int):
        self.session = session
        self.robot, self.runtime, self.motion = session.robot, session.runtime, session.motion
        self.controller = session.controller
        self.epoch = epoch
        self.recorder: EpisodeRecorder | None = None
        self.recording_decision: Literal["pending", "save", "discard"] = "pending"
        self.errors: list[tuple[str, BaseException]] = []
        self.reason: str | None = None
        self.deadline_ns: int | None = None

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
            if self.controller is not None:
                with self.motion.cleanup_stage(self.errors, "control_reset"):
                    self.controller.clear()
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
            if not self.motion.operation_current(self.epoch) or self.motion.stop_signal.is_set():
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

    def record_frame(self, row, submission) -> bool:
        """只入队一次。写盘队列满时保留已有数据并立即停止本轮。"""
        if self.recorder is not None and (issue := self.recorder.append(row, submission)):
            self.stop(issue)
            return False
        return True

    def service_between_trials(self) -> bool:
        """写盘和在途推理共用段间服务。退出或急停时先关设备。"""
        if not self.motion.accepts_operations:
            return False
        self.session.poll_operator()
        if self.motion.accepts_operations:
            self.robot.service_feedback()
        return self.motion.accepts_operations

    def finish_recording(self) -> bool:
        """首次请求收尾时冻结保存决定，等待写盘期间仍可中止会话。"""
        if not self.service_between_trials():
            return False
        with self.motion.lock:
            if not self.motion.accepts_operations:
                return False
            save = self.decide_recording(save=True)
        if self.recorder is None:
            return True
        while (result := self.recorder.finish(save=save, reason=self.reason, wait=False)) is None:
            time.sleep(0.005)
            if not self.service_between_trials():
                return False
        if result.error is not None:
            raise result.error
        return True

    def decide_recording(self, *, save: bool) -> bool:
        """持有操作锁时调用。D 键和首次收尾请求中先到的一方决定本轮去留。"""
        if self.recording_decision == "pending":
            self.recording_decision = "save" if save else "discard"
        return self.recording_decision == "save"

    def close_recording(self, errors):
        """设备已关闭。等待写盘被中断时，沿用原决定和期限继续收尾。"""
        recorder = self.recorder
        if recorder is None:
            return
        while recorder.completion is None:
            try:
                with self.motion.lock:
                    save = self.decide_recording(save=True)
                recorder.finish(save=save, reason=self.reason)
            except KeyboardInterrupt as exc:
                self.motion.record_error(errors, "recording_wait", exc)
            except BaseException as exc:  # noqa: BLE001 — 收尾失败归属最后一轮。
                self.fail("recording_finalize", exc)
                return
        result = recorder.completion
        if result.error is not None:
            self.fail("recording_finalize", result.error)
        for stage, error in result.secondary_errors:
            self.fail(stage, error)

    @abstractmethod
    def stop(self, detail: str, *, reason: EndReason = "cancelled") -> None: ...


class ExperimentSession(ABC):
    """会话持有设备与键盘。单轮控制只借用这些资源，不负责断开设备。"""

    sigterm_reason: EndReason = "quit"

    def __init__(self, runtime: RealConfig, *, on_quit=None, timing=None):
        self.runtime = runtime
        self.motion = motion = MotionAuthority()
        self.startup_epoch = motion.cancel_epoch
        self.keyboard = Keyboard(
            motion,
            bindings={
                "s": motion.request_stop,
                "c": motion.request_stop,
                "d": self.request_discard,
                "q": on_quit or motion.request_quit,
            },
        )
        self.sensors: SensorWorkers | None = None
        self.robot = Robot(runtime.arm, runtime.hand, motion=motion, check_services=self.check_services, timing=timing)
        self.episode: Episode | None = None
        self.startup_cancelled = False

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def collect(self) -> None: ...

    @abstractmethod
    def close(self, errors: list[tuple[str, BaseException]]) -> int: ...

    def run(self, termination_requested=None) -> int:
        """启动取消可以正常退出。进入控制后，所有未处理的故障都要先停机再报告。"""
        configure_logging()
        motion = self.motion
        motion.termination_requested = termination_requested
        errors: list[tuple[str, BaseException]] = []
        try:
            try:
                self.start()
            except OperationCancelled:
                self.robot.check_health()
                if motion.operation_current(self.startup_epoch):
                    raise
                self.startup_cancelled = True
                if not motion.quit_requested:
                    motion.request_quit()
                logger.info("启动已取消。")
            else:
                self.collect()
                self.robot.check_health()
        except (Exception, KeyboardInterrupt, SystemExit) as exc:
            motion.stop_signal.set()
            self.record_failure(errors, "session", exc)
            if isinstance(exc, SystemExit):
                raise
        finally:
            exit_code = self.close(errors)
        return exit_code

    def record_failure(self, errors, stage: str, exc: BaseException) -> None:
        """迟到的异常归入尚未结算的试次，已处理的主异常保留原始归因。"""
        episode = self.episode
        if episode is None:
            self.motion.record_error(errors, stage, exc)
        elif not episode.errors or episode.errors[0][1] is not exc:
            episode.fail("episode_finalize", exc)

    def check_services(self) -> None:
        if self.motion.poll_termination() and self.episode is not None:
            self.episode.stop("SIGTERM", reason=self.sigterm_reason)
        self.keyboard.check_health()
        if self.sensors is not None:
            self.sensors.check()

    def begin_trial(self, episode: Episode) -> bool:
        """试次接纳与 D 键串行。更早的停止撤销授权，更晚的丢弃只影响本段。"""
        with self.motion.lock:
            if not self.motion.operation_current(episode.epoch):
                return False
            self.motion.stop_signal.set()
            self.episode = episode
            return True

    def request_discard(self) -> None:
        with self.motion.lock:
            if self.episode is not None:
                self.episode.decide_recording(save=False)
            self.motion.request_stop()

    def wait_for_start(self, *, poll_operator=None, audio=None) -> int | None:
        """按键唤醒后先服务设备再接纳操作。同批停止键优先，H/T 完成后重新待命。"""
        while self.motion.accepts_operations:
            self.keyboard.allow_start()
            keys, _ = self.keyboard.poll(timeout=0.005)
            if not self.motion.accepts_operations:
                break
            self.robot.service_idle()
            if not keys or terminal_action(keys):
                continue
            key = next((key for key in keys if key in {"b", "h", "t"}), None)
            if key is None or (epoch := self.keyboard.accept_operation()) is None:
                continue
            if key == "b":
                return epoch
            if key == "t":
                calibrate_tactile(self.robot, epoch, poll_operator)
            else:
                operator_home(self.robot, self.runtime.environment, epoch, poll_operator=poll_operator, audio=audio)
        return None

    def close_session(self, errors: list[tuple[str, BaseException]]) -> bool:
        """先关设备，再等待最后一段写盘。返回设备是否全部关闭。"""
        try:
            device_errors = close_runtime(self.motion, self.robot, sensors=self.sensors, keyboard=self.keyboard)
            errors.extend(device_errors)
        finally:
            if self.episode is not None:
                self.episode.close_recording(errors)
        return not device_errors

    def split_errors(self, errors):
        """同一故障可能在关闭设备或模型时再次抛出。保留试次归因和独立的会话错误。"""
        trial = self.episode.errors if self.episode is not None else []
        seen = {id(exc) for _, exc in trial}
        session = []
        for stage, exc in errors:
            if id(exc) not in seen:
                session.append((stage, exc))
                seen.add(id(exc))
        return trial, session
