"""装配遥操作资源并统一启停。"""

import logging
from collections.abc import Sequence
from pathlib import Path

from dexmani_real.configs.calibration_io import load_camera_transforms, load_vr_transform
from dexmani_real.configs.teleop import DEFAULT_TASK_NAME
from dexmani_real.configs.validation import positive_seconds
from dexmani_real.control.homing import home_hand
from dexmani_real.devices.commands import HandOvercurrent, OperationCancelled
from dexmani_real.devices.hand.feedback import TACTILE_CHANNELS
from dexmani_real.devices.vr.streamer import run_vr
from dexmani_real.paths import VR_TRANSFORM_PATH
from dexmani_real.runtime.session import ExperimentSession, terminal_action
from dexmani_real.runtime.streams import SensorChannels, SensorWorkers
from dexmani_real.storage.schema import NORMAL_ENDINGS, validate_task_label
from dexmani_real.teleop.episode import TeleopEpisode
from dexmani_real.teleop.teleoperator import VRTeleoperator
from dexmani_real.ui.audio import AudioFeedback, play_wav

logger = logging.getLogger(__name__)


class TeleopSession(ExperimentSession):
    episode: TeleopEpisode | None

    def __init__(
        self,
        runtime,
        *,
        record: bool,
        episodes_dir: str,
        max_duration_s: float,
        task_name=DEFAULT_TASK_NAME,
        vr_transform_path=VR_TRANSFORM_PATH,
        camera_calibration_path=None,
    ):
        runtime.validate_robot(hand_target_hz=runtime.teleop.control_hz)
        recording_dir = None
        if record:
            validate_task_label(task_name)
            if task_name in {".", ".."} or "/" in task_name or "\\" in task_name:
                raise ValueError("task_name must be one safe directory component")
            if not isinstance(episodes_dir, str) or not episodes_dir.strip():
                raise ValueError("episodes_dir must be non-empty")
            max_duration_s = positive_seconds("max_duration_s", max_duration_s)
            runtime.camera.validate()
            recording_dir = Path(episodes_dir).expanduser().resolve() / task_name
            if not runtime.hand.enabled:
                raise ValueError("hand-disabled operation cannot record episodes")
        vr_to_robot_rotation = load_vr_transform(vr_transform_path)
        super().__init__(runtime)
        self.audio = AudioFeedback()
        self.task_name, self.recording_dir = task_name, recording_dir
        self.max_duration_s = max_duration_s if record else None
        self.extrinsics = (
            load_camera_transforms(camera_calibration_path, serial=runtime.camera.serial, optional=True)
            if record
            else None
        )
        self.teleoperator = VRTeleoperator(runtime, vr_to_robot_rotation)

    def start(self):
        """连接与回位沿用同一次启动授权。"""
        robot, runtime = self.robot, self.runtime
        motion, cancel_epoch = self.motion, self.startup_epoch
        record = self.recording_dir is not None
        channels = SensorChannels(camera=runtime.camera if record else None, vr=True)

        def check_home():
            if robot.operation_cancelled(cancel_epoch, self.poll_operator):
                raise OperationCancelled("XHand startup HOME cancelled")

        def check_startup():
            robot.service_idle()
            if self.poll_operator() or not motion.operation_current(cancel_epoch):
                raise OperationCancelled("teleop startup cancelled")

        sensors = self.sensors = SensorWorkers(channels, check_startup)
        self.audio.start()
        self.keyboard.start()
        robot.connect(tactile_channels=TACTILE_CHANNELS if record else (), record_goals=record)
        if runtime.hand.enabled:
            motion.stop_signal.set()
            logger.info("XHand 启动回位。")
            try:
                home_hand(robot, check_home)
            except HandOvercurrent:
                logger.warning("启动回位已取消，XHand 过流保护中。")
        # 相机和 VR 初始化期间保持停止，不撤销操作者的启动意图。
        robot.stop(mode="standby")
        if record:
            self.camera_snapshot = sensors.start_camera(runtime.camera, self.extrinsics)
        sensors.start("vr", run_vr, runtime.vr, hand_enabled=runtime.hand.enabled)
        if record:
            self.effective_parameters = self.recording_parameters("eef")
        check_startup()
        home = "H 先手后臂回位 | T 无接触校准触觉" if runtime.hand.enabled else "H 机械臂回位"
        print(
            f"就绪：B 开始 | 空格 离合暂停 | V 对齐恢复 | S/C 保存 | D 丢弃 | Q 保存退出 | Esc 急停 | {home}",
            flush=True,
        )

    def run_episodes(self):
        while (epoch := self.wait_for_start(poll_operator=self.poll_operator, audio=self.audio)) is not None:
            episode = TeleopEpisode(self, epoch)
            if not self.begin_episode(episode):
                continue
            episode.run()
            if not episode.finish_recording():
                break
            self.play_recording_feedback(episode)
            self.episode = None
            if self.motion.accepts_operations:
                logger.info("B 新段 | H 回位 | Q 退出")

    def play_recording_feedback(self, episode: TeleopEpisode, *, failed=False):
        """仅在正常收尾后播放保存或丢弃提示。"""
        recorder = episode.recorder
        if recorder is None or failed or self.motion.estop_request:
            return
        completion = recorder.completion
        if completion is None or episode.reason not in NORMAL_ENDINGS:
            return
        if episode.save_recording is False:
            self.audio.play("discard")
        elif completion.raw["status"] == "published" and completion.raw["recording_truncated_reason"] is None:
            self.audio.play("save")

    def poll_operator(self, commands: Sequence[str] | None = None) -> bool:
        """控制拍传入与停止信号同步读取的按键，准备与收尾阶段即时读取。"""
        if commands is None:
            commands, _ = self.keyboard.poll(timeout=0)
        if (action := terminal_action(commands)) is None:
            if self.episode is not None:
                if "space" in commands:
                    self.episode.clutch_requested = True
                elif "v" in commands:
                    self.episode.resume_tracking()
            return False
        reason, detail = action
        motion = self.motion
        if reason == "estop":
            self.audio.play("emergency")
        elif motion.estop_request or (motion.quit_requested and reason != "quit"):
            return True
        if self.episode is not None:
            self.episode.stop(detail, reason=reason)
        return True

    def close(self, errors) -> int:
        """先停设备和录制，再关闭语音并报告错误。"""
        motion, audio = self.motion, self.audio
        episode = self.episode
        if motion.estop_request or errors or (episode is not None and episode.errors):
            with motion.cleanup_stage(errors, "audio_feedback"):
                audio.play("emergency")
        try:
            devices_closed = self.close_session(errors)
        finally:
            trial, session = self.split_errors(errors)
            errors = trial + session
            if episode is not None:
                with motion.cleanup_stage(errors, "reporting"):
                    self.play_recording_feedback(episode, failed=bool(errors))
            if motion.estop_request or errors:
                with motion.cleanup_stage(errors, "audio_feedback"):
                    audio.play("emergency")
            with motion.cleanup_stage(errors, "audio_close"):
                audio.close()
        if not errors and motion.quit_requested and not motion.estop_request and not self.startup_cancelled:
            with motion.cleanup_stage(errors, "audio_feedback"):
                play_wav("操作结束.wav")
        with motion.cleanup_stage(errors, "reporting"):
            for stage, error in errors:
                level = logging.WARNING if stage == "audio_close" and isinstance(error, Exception) else logging.ERROR
                logger.log(level, "teleop %s failed", stage, exc_info=error)

        self.check_background_shutdown(devices_closed, errors)
        failed = any(stage != "audio_close" or not isinstance(error, Exception) for stage, error in errors)
        return int(not motion.quit_requested or failed or motion.estop_request)
