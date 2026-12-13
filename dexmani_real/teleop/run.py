"""装配遥操作资源并统一启停。"""

import logging
import multiprocessing as mp
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from dexmani_real.calibration.vr_heading import load_vr_transform
from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.config.teleop import DEFAULT_TASK_NAME
from dexmani_real.data.raw import validate_task_label
from dexmani_real.data.recorder import format_recording_result
from dexmani_real.ipc.sensors import SensorChannels
from dexmani_real.robot.commands import OperationCancelled
from dexmani_real.robot.home import home_hand
from dexmani_real.robot.system import Robot
from dexmani_real.robot.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.runtime.keyboard import Keyboard
from dexmani_real.runtime.lifecycle import (
    BackgroundShutdownTimeout,
    SensorWorkers,
    close_session,
)
from dexmani_real.runtime.state import SessionState
from dexmani_real.runtime.trace import TeleopTiming
from dexmani_real.teleop.audio import AudioFeedback, play_wav
from dexmani_real.teleop.loop import TeleopLoop
from dexmani_real.teleop.tracking import calibrate_hand
from dexmani_real.teleop.vr import VRController
from dexmani_real.utils.log import configure_logging

logger = logging.getLogger(__name__)


def run_teleop(
    runtime,
    *,
    record: bool,
    episodes_dir: str,
    max_duration_s: float,
    task_name=DEFAULT_TASK_NAME,
    vr_transform_path=VR_TRANSFORM_PATH,
    camera_calibration_path=None,
    timing_output: str | Path | None = None,
    termination_requested: Callable[[], bool] | None = None,
) -> int:
    """装配遥操作资源并收尾。"""
    configure_logging()
    runtime.validate_robot(hand_target_hz=runtime.teleop.control_hz)
    recording_dir = None
    if record:
        validate_task_label(task_name)
        if task_name in {".", ".."} or "/" in task_name or "\\" in task_name:
            raise ValueError("task_name must be one safe directory component")
        if not isinstance(episodes_dir, str) or not episodes_dir.strip():
            raise ValueError("episodes_dir must be non-empty")
        if not np.isfinite(max_duration_s) or max_duration_s <= 0:
            raise ValueError("max_duration_s must be finite and positive")
        runtime.camera.validate()
        recording_dir = Path(episodes_dir).expanduser().resolve() / task_name
        if not runtime.hand.enabled:
            raise ValueError("hand-disabled operation cannot record episodes")
    vr_to_robot_rotation = load_vr_transform(vr_transform_path)
    timing = None
    if timing_output is not None:
        timing = TeleopTiming(
            timing_output, mode="vr", control_hz=runtime.teleop.control_hz,
            arm=runtime.arm, motion=runtime.motion,
        )
        timing.metadata.update(
            record=record,
            hand_enabled=runtime.hand.enabled,
            hand_retargeting=asdict(runtime.hand_retargeting) if runtime.hand.enabled else None,
            **asdict(runtime.teleop),
        )
    controller = VRController(runtime, vr_to_robot_rotation, timing=timing)
    ctx = mp.get_context("spawn")
    runtime_state = SessionState()
    motion = runtime_state.motion
    startup_cancel_epoch = motion.cancel_epoch
    sensors = SensorWorkers(SensorChannels(ctx, camera=runtime.camera if record else None, vr=True))
    keyboard = Keyboard(
        motion=motion,
        bindings={"s": motion.request_stop, "c": motion.request_stop, "d": runtime_state.request_discard},
    )

    def check_termination() -> None:
        if termination_requested is None or not termination_requested() or not motion.accepts_operations:
            return
        motion.request_quit()
        logger.info("收到 SIGTERM，正在结束采集会话。")
        if loop.episode_cancel_epoch is not None:
            loop.request_episode_end("SIGTERM")

    def check_services() -> None:
        check_termination()
        keyboard.check_health()
        sensors.check()

    robot = Robot(
        runtime.arm, runtime.hand, motion=motion, check_services=check_services, timing=timing,
        hand_tactile_channels=TACTILE_CHANNELS if record else (),
    )
    loop = TeleopLoop(
        runtime_state, runtime, robot,
        sensors=sensors, controller=controller, keyboard=keyboard, audio=AudioFeedback(),
        task_label=task_name, recording_dir=recording_dir, max_duration_s=max_duration_s, timing=timing,
    )
    keyboard.bindings["q"] = loop.handle_quit_key
    try:
        try:
            initialize_teleop(
                loop, ctx, cancel_epoch=startup_cancel_epoch, check_termination=check_termination,
                camera_calibration_path=camera_calibration_path,
            )
        except OperationCancelled:
            robot.check_health()
            if motion.operation_current(startup_cancel_epoch):
                raise
            if not motion.quit_requested:
                motion.request_quit()
            logger.info("Teleop startup cancelled")
        else:
            loop.run()
            robot.check_health()
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 — 完成会话收尾后报告并返回失败状态。
        motion.stop_signal.set()
        if isinstance(exc, KeyboardInterrupt):
            motion.request_emergency_stop()
        loop.errors.insert(0, ("session", exc))
        with motion.cleanup_stage(loop.errors, "audio_feedback"):
            loop.audio.play("emergency")
    finally:
        exit_code = close_teleop(loop)
    return exit_code


def initialize_teleop(loop, ctx, *, cancel_epoch, check_termination, camera_calibration_path) -> None:
    """连接设备并完成回位、相机与 VR 标定，全程沿用同一次启动授权。"""
    robot, sensors, runtime = loop.robot, loop.sensors, loop.runtime
    motion = loop.runtime_state.motion

    def cancelled():
        return loop.poll_blocking_commands() or motion.cancel_epoch != cancel_epoch

    def check_home():
        if cancelled():
            raise OperationCancelled("XHand startup HOME cancelled")

    def camera_allowed():
        check_termination()
        loop.keyboard.check_health()
        return motion.operation_current(cancel_epoch)

    def vr_allowed():
        if cancelled():
            return False
        robot.service_idle()
        return True

    loop.audio.start()
    loop.keyboard.start()
    robot.connect()
    if runtime.hand.enabled:
        motion.stop_signal.set()
        logger.info("XHand 启动回位。")
        home_hand(robot, check_home)
    # 相机和 VR 初始化期间保持停止，不撤销操作者的启动意图。
    robot.stop()
    if loop.recording_dir is not None:
        loop.camera_snapshot = sensors.start_camera(
            ctx, runtime.camera, camera_calibration_path, may_start=camera_allowed,
            extrinsics="optional",
        )
    robot.check_health()
    if not motion.operation_current(cancel_epoch):
        raise OperationCancelled("startup cancelled")
    sensors.start_vr(ctx, runtime.vr, hand_enabled=runtime.hand.enabled, may_start=vr_allowed)
    calibrate_hand(loop.controller.hand_retargeter, sensors.channels, runtime.teleop.vr_stale_threshold_s, vr_allowed)
    if cancelled():
        raise OperationCancelled("teleop startup cancelled")
    print(
        "就绪：B 空闲时开始新段 | S/C 保存结束本段 | D 丢弃本段 | "
        "Q 第一次提示，第二次保存并退出 | Esc 急停 | "
        + ("H 空闲时先手后臂回位 | T 空闲且确认五指无接触时校准触觉。"
           if runtime.hand.enabled else "H 空闲时机械臂回位。"),
        flush=True,
    )


def close_teleop(loop: TeleopLoop) -> int:
    """先停设备和录制，再关闭语音、保存时序并报告错误。"""
    motion = loop.runtime_state.motion
    recorder, audio, errors = loop.recorder, loop.audio, loop.errors
    pending = recorder is not None and recorder.completion is None
    try:
        devices_closed, _ = close_session(
            loop.runtime_state, loop.robot, sensors=loop.sensors, keyboard=loop.keyboard, errors=errors,
            recorder=recorder, reason=loop.pending_termination_reason,
        )
    finally:
        with motion.cleanup_stage(errors, "audio_feedback"):
            if motion.estop_request or errors:
                audio.play("emergency")
            elif pending:
                loop.play_recording_result()
        with motion.cleanup_stage(errors, "audio_close"):
            audio.close()
    if not errors and loop.quit_presses == 2 and not motion.estop_request:
        with motion.cleanup_stage(errors, "audio_feedback"):
            play_wav("操作结束.wav")
    if loop.timing is not None:
        with motion.cleanup_stage(errors, "timing_output"):
            loop.timing.write()
    completion = recorder.completion if recorder is not None else None
    with motion.cleanup_stage(errors, "reporting"):
        if completion is not None and (pending or completion.error is not None):
            level, description = format_recording_result(completion.raw)
            logger.log(level, "%s", description)
        seen = set()
        for stage, error in errors:
            if id(error) in seen:
                continue
            seen.add(id(error))
            level = logging.WARNING if stage == "audio_close" and isinstance(error, Exception) else logging.ERROR
            logger.log(level, "teleop %s failed", stage, exc_info=error)

    if (devices_closed and recorder is not None and recorder.writer_pending
            and completion is not None and completion.timed_out):
        raise BackgroundShutdownTimeout("recording writer still active") from errors[0][1]

    failed = any(stage != "audio_close" or not isinstance(error, Exception) for stage, error in errors)
    return int(not motion.quit_requested or failed or motion.estop_request)
