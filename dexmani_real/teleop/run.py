"""装配遥操作资源并统一启停。"""

import logging
import multiprocessing as mp
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from dexmani_real import ASSET_DIR
from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.config.teleop import DEFAULT_TASK_NAME
from dexmani_real.control.actions import ActionMapper
from dexmani_real.data.raw import validate_task_label
from dexmani_real.data.recorder import format_recording_result
from dexmani_real.ipc.sensors import SensorChannels
from dexmani_real.robot.commands import OperationCancelled
from dexmani_real.robot.home import home_hand
from dexmani_real.robot.system import (
    Robot,
    validate_robot_config,
    validate_xhand_target_rate,
)
from dexmani_real.robot.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.runtime.keyboard import Keyboard
from dexmani_real.runtime.lifecycle import (
    VR_READY_TIMEOUT_S,
    BackgroundShutdownTimeout,
    SensorWorkers,
    close_runtime,
)
from dexmani_real.runtime.state import SessionState
from dexmani_real.runtime.teleop_timing import TeleopTiming
from dexmani_real.sensor.vr import run_vr
from dexmani_real.teleop.audio import AudioFeedback, play_wav
from dexmani_real.teleop.loop import TeleopLoop
from dexmani_real.teleop.vr import VRController
from dexmani_real.utils.camera_calibrate.extrinsics import (
    load_optional_camera_extrinsics,
)
from dexmani_real.utils.log import configure_logging
from dexmani_real.utils.timing import sample_is_fresh, sampling_clock_ns
from dexmani_real.utils.vr_heading import load_vr_transform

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
    validate_robot_config(runtime)
    period_ns = sampling_clock_ns(runtime.teleop.control_hz)
    if runtime.hand.enabled:
        validate_xhand_target_rate(runtime.teleop.control_hz)
        runtime.hand.validate_home()
    runtime.teleop.validate()
    lease_ns = int(runtime.teleop.target_max_age_s * 1e9)
    if period_ns >= lease_ns:
        raise ValueError(
            f"teleop.control_hz gives a {period_ns} ns period, which must be "
            f"shorter than the teleop.target_max_age_s command lease ({lease_ns} ns)"
        )
    runtime.vr.validate()
    if record:
        validate_task_label(task_name)
        if task_name in {".", ".."} or "/" in task_name or "\\" in task_name:
            raise ValueError("task_name must be one safe directory component")
        if not isinstance(episodes_dir, str) or not episodes_dir.strip():
            raise ValueError("episodes_dir must be non-empty")
        if not np.isfinite(max_duration_s) or max_duration_s <= 0:
            raise ValueError("max_duration_s must be finite and positive")
        runtime.camera.validate()
    recording_dir = (
        Path(episodes_dir).expanduser().resolve() / task_name if record else None
    )
    if not runtime.hand.enabled and record:
        raise ValueError("hand-disabled operation cannot record episodes")
    vr_to_robot_rotation = load_vr_transform(vr_transform_path)
    timing = (
        TeleopTiming(
            timing_output, mode="vr", control_hz=runtime.teleop.control_hz,
            arm=runtime.arm, motion=runtime.motion,
        )
        if timing_output is not None else None
    )
    if timing is not None:
        timing.add(
            "config", record=record, vr_pos_scale=runtime.teleop.vr_pos_scale,
            ema_alpha_pos=runtime.teleop.ema_alpha_pos, ema_alpha_rot=runtime.teleop.ema_alpha_rot,
            target_max_age_s=runtime.teleop.target_max_age_s, hand_enabled=runtime.hand.enabled,
        )
    hand_retargeter = None
    if runtime.hand.enabled:
        from dexmani_real.teleop.retargeting.solver import HandRetargeter

        hand_retargeter = HandRetargeter(runtime.hand_retargeting, runtime.hand)
    controller = VRController(
        ActionMapper.for_mode(
            "eef",
            arm=runtime.arm,
            hand=runtime.hand,
            motion=runtime.motion,
            environment=runtime.environment,
        ),
        hand_retargeter,
        runtime.teleop,
        vr_to_robot_rotation,
        timing=timing,
    )
    ctx = mp.get_context("spawn")
    runtime_state = SessionState()
    motion = runtime_state.motion
    startup_cancel_epoch = motion.cancel_epoch
    channels = SensorChannels(
        ctx,
        camera=runtime.camera if record else None,
        vr=True,
    )
    sensors = robot = None
    loop = None
    keyboard = audio = None
    errors: list[tuple[str, BaseException]] = []

    def check_termination() -> None:
        if termination_requested is None or not termination_requested() or not motion.accepts_operations:
            return
        motion.request_quit()
        logger.info("收到 SIGTERM，正在结束采集会话。")
        if loop is not None and loop.episode_cancel_epoch is not None:
            loop.request_episode_end("SIGTERM")

    try:
        try:
            sensors = SensorWorkers(channels)
            keyboard = Keyboard(
                motion=motion,
                bindings={
                    "s": motion.request_stop,
                    "c": motion.request_stop,
                    "d": runtime_state.request_discard,
                },
            )

            def check_services() -> None:
                check_termination()
                keyboard.check_health()
                sensors.check()

            robot = Robot(
                runtime.arm,
                runtime.hand,
                motion=motion,
                check_services=check_services, timing=timing,
                hand_tactile_channels=TACTILE_CHANNELS if record else (),
            )
            audio = AudioFeedback()
            loop = TeleopLoop(
                runtime_state,
                runtime,
                robot,
                control_dt_ns=period_ns,
                task_label=task_name,
                sensors=sensors,
                controller=controller,
                keyboard=keyboard,
                audio=audio,
                recording_dir=recording_dir,
                max_duration_s=max_duration_s,
                timing=timing,
            )
            keyboard.bindings["q"] = loop.handle_quit_key
            keyboard.start()

            def startup_allowed() -> bool:
                check_termination()
                keyboard.check_health()
                return motion.operation_current(startup_cancel_epoch)

            robot.connect()
            if runtime.hand.enabled:
                # 立即请求机械臂停止，手部回位完成后再保持实测位置。
                motion.stop_signal.set()

                def check_startup_home():
                    if (
                        loop.poll_blocking_commands()
                        or motion.cancel_epoch != startup_cancel_epoch
                    ):
                        raise OperationCancelled("XHand startup HOME cancelled")

                logger.info("XHand 启动回位。")
                home_hand(robot, check_startup_home)
            # 相机/VR 启动和标定期间保持停止，不撤销操作者的启动意图。
            robot.stop()
            if record:
                loop.camera_snapshot = sensors.start_camera(
                    ctx, runtime.camera, camera_calibration_path, may_start=startup_allowed,
                    load_extrinsics=load_optional_camera_extrinsics,
                )
            robot.check_health()
            if not motion.operation_current(startup_cancel_epoch):
                raise OperationCancelled("startup cancelled")
            initialize_teleop(
                loop,
                ctx.Process(
                    name="vr", target=run_vr, args=(channels, runtime.vr),
                    kwargs={"hand_enabled": runtime.hand.enabled},
                ),
                cancel_epoch=startup_cancel_epoch,
            )
        except OperationCancelled:
            if robot is not None:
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
        errors.append(("session", exc))
        if audio is not None:
            with motion.cleanup_stage(errors, "audio_feedback"):
                audio.play_emergency()
    finally:
        recording_finishing = loop is not None and loop.recording.recorder is not None
        try:
            device_errors: list[tuple[str, BaseException]] = []
            with motion.cleanup_stage(device_errors, "runtime_cleanup"):
                device_errors.extend(close_runtime(motion, robot, sensors=sensors, keyboard=keyboard))
            errors.extend(device_errors)
        finally:
            try:
                if loop is not None:
                    errors.extend(loop.recording.finish_on_shutdown(
                        loop.pending_termination_reason, session_errors=errors,
                    ))
            finally:
                if loop is not None:
                    errors.extend(loop.errors)
                if audio is not None:
                    try:
                        with motion.cleanup_stage(errors, "audio_feedback"):
                            if motion.estop_request or errors:
                                audio.play_emergency()
                            elif loop is not None and recording_finishing:
                                loop.play_recording_result()
                    finally:
                        with motion.cleanup_stage(errors, "audio_close"):
                            audio.close()
        if (not errors and loop is not None and loop.quit_presses == 2 and not motion.estop_request):
            with motion.cleanup_stage(errors, "audio_feedback"):
                play_wav(ASSET_DIR / "audio" / "操作结束.wav", timeout_s=5.0)
        if timing is not None:
            with motion.cleanup_stage(errors, "timing_output"):
                timing.write()
        completion = loop.recording.completion if loop is not None else None
        with motion.cleanup_stage(errors, "reporting"):
            if completion is not None and (recording_finishing or completion.error is not None):
                level, description = format_recording_result(completion.raw)
                logger.log(level, "%s", description)
            seen = set()
            for stage, error in tuple(errors):
                if id(error) in seen:
                    continue
                seen.add(id(error))
                level = logging.WARNING if stage == "audio_close" and isinstance(error, Exception) else logging.ERROR
                logger.log(level, "teleop %s failed", stage, exc_info=(type(error), error, error.__traceback__))

        if (not device_errors and loop is not None and completion is not None and completion.timed_out
                and loop.recording.writer_pending):
            raise BackgroundShutdownTimeout("recording writer still active") from errors[0][1]

    failed = any(stage != "audio_close" or not isinstance(error, Exception) for stage, error in errors)
    return int(not motion.quit_requested or failed or motion.estop_request)


def initialize_teleop(loop, vr_process, *, cancel_epoch) -> None:
    def may_start():
        if loop.poll_blocking_commands() or loop.runtime_state.motion.cancel_epoch != cancel_epoch:
            return False
        loop.robot.service_idle()
        loop.keyboard.check_health()
        return True

    loop.sensors.start(
        vr_process,
        ring=loop.sensors.channels.vr_ring,
        timeout_s=VR_READY_TIMEOUT_S,
        may_start=may_start,
    )
    calibrate_hand(loop, cancel_epoch)
    if loop.poll_blocking_commands() or loop.runtime_state.motion.cancel_epoch != cancel_epoch:
        raise OperationCancelled("teleop startup cancelled")
    print(
        "就绪：B 空闲时开始新段 | S/C 保存结束本段 | D 丢弃本段 | "
        "Q 第一次提示，第二次保存并退出 | Esc 急停 | H 空闲时先手后臂回位 | "
        "T 空闲且确认五指无接触时校准触觉。",
        flush=True,
    )


def calibrate_hand(loop, cancel_epoch) -> None:
    """只统计新鲜的独立关键点包。"""
    retargeter = loop.controller.hand_retargeter
    if retargeter is None:
        return
    from dexmani_real.teleop.retargeting.landmarks import (
        HandGeometryRejected,
        hand_lengths,
        prepare_landmarks,
    )

    config = retargeter.config
    print("正在标定手部骨长：请保持右手清晰可见；无需保持伸直。S 或 Esc 可取消，按两次 Q 退出。", flush=True)
    deadline_ns = time.monotonic_ns() + int(config.calibration_timeout_s * 1e9)
    measurements: list[np.ndarray] = []
    channels = loop.sensors.channels
    connection_epoch = channels.vr_connection_epoch.value
    last_sequence = 0
    last_error = "no fresh hand frames"
    while True:
        if loop.poll_blocking_commands() or loop.runtime_state.motion.cancel_epoch != cancel_epoch:
            raise OperationCancelled("hand calibration cancelled")
        loop.robot.service_idle()
        current_epoch = channels.vr_connection_epoch.value
        if current_epoch != connection_epoch:
            connection_epoch = current_epoch
            measurements.clear()
            last_error = "VR transport disconnected"
        if len(measurements) >= config.calibration_samples:
            break
        result = channels.vr_ring.read()
        if result is not None:
            frame, _ = result
            sequence = int(frame["landmarks_sequence_id"])
            stamp = int(frame["landmarks_recv_ts_ns"])
            now_ns = time.monotonic_ns()
            if (
                int(frame["connection_epoch"]) == connection_epoch
                and sequence > last_sequence
                and stamp < deadline_ns
                and sample_is_fresh(stamp, loop.runtime.teleop.vr_stale_threshold_s, now_ns)
            ):
                last_sequence = sequence
                try:
                    measurement = hand_lengths(prepare_landmarks(frame["landmarks"]))
                except HandGeometryRejected as exc:
                    last_error = str(exc)
                else:
                    measurements.append(measurement)
                    if len(measurements) == config.calibration_samples:
                        continue  # 不再等待采样，先复核取消状态和连接 epoch。
        if time.monotonic_ns() >= deadline_ns:
            raise RuntimeError(
                f"hand calibration timed out ({len(measurements)}/{config.calibration_samples}): {last_error}"
            )
        time.sleep(0.005)
    retargeter.calibrate(measurements)
    logger.info("Hand morphology calibrated from %s distinct landmark packets", len(measurements))
