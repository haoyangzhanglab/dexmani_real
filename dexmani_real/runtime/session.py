"""管理一次实验会话的设备、操作授权、待命按键和退出。"""

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import asdict
from typing import Any

from dexmani_real.configs.real import RealConfig
from dexmani_real.configs.validation import config_values
from dexmani_real.control.homing import HomePathRejected, home_robot
from dexmani_real.devices.authority import MotionAuthority
from dexmani_real.devices.commands import FeedbackUnavailable, HandOvercurrent, HomeTimeout, OperationCancelled
from dexmani_real.devices.robot import Robot
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.runtime.episode import EndReason, Episode
from dexmani_real.runtime.lifecycle import BackgroundShutdownTimeout, close_runtime
from dexmani_real.runtime.streams import SensorWorkers
from dexmani_real.ui.keyboard import Keyboard
from dexmani_real.utils.log import configure_logging

logger = logging.getLogger(__name__)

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


def operator_home(robot, epoch, *, poll_operator=None, audio=None) -> None:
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
        home_robot(robot, cancel_epoch=epoch, poll_operator=poll_operator)
    except (HomePathRejected, FeedbackUnavailable, HomeTimeout) as exc:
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
    except HandOvercurrent:
        robot.check_health()
        logger.warning("触觉校准因过流中止。")
    except OperationCancelled as exc:
        if not robot.operation_cancelled(epoch):
            raise
        logger.info("触觉校准已取消：%s", exc)


class ExperimentSession(ABC):
    """会话持有设备与键盘。单轮控制只借用这些资源，不负责断开设备。"""

    max_duration_s: float | None

    def __init__(self, runtime: RealConfig):
        self.runtime = runtime
        self.motion = motion = MotionAuthority()
        # 采集、策略推理及人工接管只提示过流。独立回放、点动和设备检查沿用停机保护。
        motion.hand_overcurrent_warn_only.value = True
        self.startup_epoch = motion.cancel_epoch
        bindings = {
            "s": motion.request_stop,
            "c": motion.request_stop,
            "d": self.request_discard,
            "q": motion.request_quit,
        }
        self.keyboard = Keyboard(motion, bindings=bindings, operation_keys=frozenset({"b", "h", "t"}))
        self.sensors: SensorWorkers | None = None
        self.robot = Robot(runtime.arm, runtime.hand, motion=motion, check_services=self.check_services)
        self.episode: Episode | None = None
        self.camera_snapshot: CameraSnapshot | None = None
        self.teleoperator: Any = None
        self.startup_cancelled = False

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def run_episodes(self) -> None: ...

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
                self.run_episodes()
                self.robot.check_health()
        except (Exception, KeyboardInterrupt, SystemExit) as exc:
            motion.stop_signal.set()
            self.record_failure(errors, exc)
            if isinstance(exc, SystemExit):
                raise
        finally:
            exit_code = self.close(errors)
        return exit_code

    def recording_parameters(self, action_mode: str, *, table_plane=None) -> dict:
        # 关节策略在 VR 接管时同样会使用 IK 和手形重定向。
        runtime = self.runtime
        hand = asdict(runtime.hand)
        if runtime.hand.comm_type != "serial":
            hand.pop("baudrate")
        parameters: dict = {"arm": asdict(runtime.arm), "hand": hand, "max_duration_s": self.max_duration_s}
        if action_mode == "eef" or self.teleoperator is not None:
            from dexmani_real.control.ik import ik_recording_parameters

            parameters["motion"] = asdict(runtime.motion)
            parameters["ik_solver"] = ik_recording_parameters()
            parameters["environment"] = {
                "workspace": asdict(runtime.environment.workspace),
                "eef_workspace_tolerance_m": runtime.environment.eef_workspace_tolerance_m,
            }
        if self.camera_snapshot is not None:
            parameters["camera_config"] = asdict(runtime.camera)
            if self.camera_snapshot.T_xarm_base_from_color is not None and runtime.environment.table_plane_path:
                try:
                    parameters["table_plane_abcd"] = (
                        table_plane if table_plane is not None else runtime.load_pointcloud_plane()
                    )
                except FileNotFoundError:
                    logger.warning("未找到桌面标定。本轮不能导出需要去桌面的点云。")
        if self.teleoperator is not None:
            parameters.update(self.teleoperator.recording_parameters(), vr=asdict(runtime.vr))
        return config_values(parameters)

    def record_failure(self, errors, exc: BaseException) -> None:
        """迟到的异常归入尚未结算的试次，已处理的主异常保留原始归因。"""
        episode = self.episode
        if episode is None:
            self.motion.record_error(errors, "session", exc)
        else:
            episode.fail("episode_finalize", exc)

    def check_services(self) -> None:
        if self.motion.poll_termination() and self.episode is not None:
            self.episode.stop("SIGTERM")
        self.keyboard.check_health()
        if self.sensors is not None:
            self.sensors.check()

    def begin_episode(self, episode: Episode) -> bool:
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
            if self.motion.hand_recovery_pending:
                if key != "b":
                    logger.warning("XHand 待恢复，禁止回位和校准。请确认物体有支撑且设备保护解除后按 B。")
                    continue
                try:
                    if not self.robot.recover_hand(epoch, self.keyboard.polled_operation_ns):
                        logger.warning("XHand 保持未确认，仍在保护中。")
                        continue
                except OperationCancelled as exc:
                    self.robot.check_health()
                    logger.warning("XHand 未恢复，%s", exc)
                    continue
                logger.info("XHand 实测位置保持已确认。再次按 B 开始。")
                continue
            if key == "b":
                return epoch
            # 回位和触觉校准都是独立操作，期间仍须立即响应过流。
            self.motion.hand_overcurrent_warn_only.value = False
            try:
                if key == "t":
                    calibrate_tactile(self.robot, epoch, poll_operator)
                else:
                    operator_home(self.robot, epoch, poll_operator=poll_operator, audio=audio)
            finally:
                self.motion.hand_overcurrent_warn_only.value = True
        return None

    def close_session(self, errors: list[tuple[str, BaseException]], *, defer_recording=False) -> bool:
        """先关设备，再等待最后一段写盘。返回设备是否全部关闭。"""
        try:
            device_errors = close_runtime(self.motion, self.robot, sensors=self.sensors, keyboard=self.keyboard)
            errors.extend(device_errors)
        finally:
            if self.episode is not None and not defer_recording:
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

    def check_background_shutdown(
        self, devices_closed: bool, errors, *, model_close: Future | None = None, scene_task: Future | None = None
    ) -> None:
        """设备已关闭且录制完成或超时，才允许 CLI 放弃仍未退出的后台线程。"""
        if not devices_closed:
            return
        pending = []
        recorder = self.episode.recorder if self.episode is not None else None
        if recorder is not None and not recorder.closed.is_set():
            # 每轮独占一次写盘。线程仍在运行时，只有等待超时才会产生收尾结果。
            if recorder.completion is None:
                return
            pending.append("recording writer")
        if model_close is not None and not model_close.done():
            pending.append("policy model")
        if scene_task is not None and not scene_task.done():
            pending.append("scene projection")
        if pending:
            raise BackgroundShutdownTimeout(f"still active: {', '.join(pending)}") from errors[0][1]
