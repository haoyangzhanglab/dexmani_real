"""装配遥操作资源并统一启停。"""

import logging
from collections.abc import Sequence
from pathlib import Path

from dexmani_real.config import positive_seconds
from dexmani_real.config.calibration import load_vr_transform
from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.config.teleop import DEFAULT_TASK_NAME
from dexmani_real.control.homing import home_hand
from dexmani_real.data.schema import validate_task_label
from dexmani_real.experiments.lifecycle import check_background_shutdown
from dexmani_real.experiments.results import CommandTiming, format_recording_result
from dexmani_real.experiments.session import ExperimentSession, terminal_action
from dexmani_real.experiments.teleop import TeleopEpisode
from dexmani_real.robot.commands import OperationCancelled
from dexmani_real.robot.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.sensors.streams import SensorChannels, SensorWorkers
from dexmani_real.teleop.audio import AudioFeedback, play_wav
from dexmani_real.teleop.tracking import start_vr
from dexmani_real.teleop.vr import VRTeleoperator

logger = logging.getLogger(__name__)


class TeleopSession(ExperimentSession):
    episode: TeleopEpisode | None
    sigterm_reason = "cancelled"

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
        timing_output: str | Path | None = None,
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
        super().__init__(runtime, on_quit=self.handle_quit_key)
        self.timing = None
        if timing_output is not None:
            self.timing = CommandTiming(timing_output, mode="vr", control_hz=runtime.teleop.control_hz)
        self.audio = AudioFeedback()
        self.quit_presses = 0
        self.episode_index = 0
        self.task_name, self.recording_dir = task_name, recording_dir
        self.max_duration_s = max_duration_s if record else None
        self.camera_calibration_path = camera_calibration_path
        self.teleoperator = VRTeleoperator(runtime, vr_to_robot_rotation)

    def start(self):
        """连接、回位和标定沿用同一次启动授权。"""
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
        robot.connect(tactile_channels=TACTILE_CHANNELS if record else ())
        if runtime.hand.enabled:
            motion.stop_signal.set()
            logger.info("XHand 启动回位。")
            home_hand(robot, check_home)
        # 相机和 VR 初始化期间保持停止，不撤销操作者的启动意图。
        robot.stop()
        if record:
            self.camera_snapshot = sensors.start_camera(
                runtime.camera, self.camera_calibration_path, extrinsics="optional"
            )
        start_vr(sensors, self.teleoperator, runtime.vr)
        if record:
            self.effective_parameters = self.recording_parameters("eef")
        check_startup()
        home = "H 先手后臂回位 | T 无接触校准触觉" if runtime.hand.enabled else "H 机械臂回位"
        print(f"就绪：B 开始 | S/C 保存 | D 丢弃 | 连按两次 Q 保存退出 | Esc 急停 | {home}", flush=True)

    def run_episodes(self):
        while (epoch := self.wait_for_start(poll_operator=self.poll_operator, audio=self.audio)) is not None:
            episode = TeleopEpisode(self, epoch)
            with self.keyboard.condition:  # 与按键线程中的 Q 确认串行。
                if not self.begin_episode(episode):
                    continue
                self.quit_presses = 0
            self.episode_index += 1
            episode.run()
            if not episode.finish_recording():
                break
            self.report_episode(episode)
            self.episode = None
            if self.motion.accepts_operations:
                logger.info("停止流程已完成；遥操作控制锚点已清空。检查上方结束原因及录制结果后按 B 开始新段。")

    def report_episode(self, episode: TeleopEpisode, *, failed=False):
        """写盘收尾后统一报告。故障和急停时不播放保存或丢弃提示。"""
        recorder = episode.recorder
        level, text = format_recording_result(recorder.result() if recorder is not None else None)
        details = episode.submission_failures + episode.details
        logger.log(
            level, "第 %03d 段遥操作结束，原因 %s，详情 %s\n%s", self.episode_index, episode.reason, details, text
        )
        if recorder is None or failed or self.motion.estop_request:
            return
        completion = recorder.completion
        if completion is None or completion.reason not in {"operator", "quit", "duration_complete"}:
            return
        if not completion.save:
            self.audio.play("discard")
        elif completion.raw["status"] == "published" and completion.raw["recording_truncated_reason"] is None:
            self.audio.play("save")

    def handle_quit_key(self) -> bool:
        """确认退出时在按键线程请求停止，并接纳 Q 事件。"""
        if not self.motion.accepts_operations:
            return False
        self.quit_presses += 1
        if self.quit_presses == 2:
            self.motion.request_quit()
            return True
        self.audio.play("quit")
        logger.info("准备退出遥操作，再按一次 Q 保存并退出。")
        return False

    def poll_operator(self, commands: Sequence[str] | None = None) -> bool:
        """控制拍传入与停止信号同步读取的按键，准备与收尾阶段即时读取。"""
        if commands is None:
            commands, _ = self.keyboard.poll(timeout=0)
        if (action := terminal_action(commands)) is None:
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
        """先停设备和录制，再关闭语音、保存时序并报告错误。"""
        motion, audio = self.motion, self.audio
        episode = self.episode
        if motion.estop_request or errors or (episode is not None and episode.errors):
            with motion.cleanup_stage(errors, "audio_feedback"):
                audio.play("emergency")
        recorder = episode.recorder if episode is not None else None
        try:
            devices_closed = self.close_session(errors)
        finally:
            trial, session = self.split_errors(errors)
            errors = trial + session
            if episode is not None:
                with motion.cleanup_stage(errors, "reporting"):
                    self.report_episode(episode, failed=bool(errors))
            if motion.estop_request or errors:
                with motion.cleanup_stage(errors, "audio_feedback"):
                    audio.play("emergency")
            with motion.cleanup_stage(errors, "audio_close"):
                audio.close()
        if not errors and self.quit_presses == 2 and not motion.estop_request:
            with motion.cleanup_stage(errors, "audio_feedback"):
                play_wav("操作结束.wav")
        if self.timing is not None:
            with motion.cleanup_stage(errors, "timing_output"):
                self.timing.write()
        with motion.cleanup_stage(errors, "reporting"):
            for stage, error in errors:
                level = logging.WARNING if stage == "audio_close" and isinstance(error, Exception) else logging.ERROR
                logger.log(level, "teleop %s failed", stage, exc_info=error)

        check_background_shutdown(devices_closed, recorder, errors)
        failed = any(stage != "audio_close" or not isinstance(error, Exception) for stage, error in errors)
        return int(not motion.quit_requested or failed or motion.estop_request)
