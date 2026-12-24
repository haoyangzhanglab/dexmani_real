"""管理一次实验会话的设备、操作授权、待命按键和退出。"""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pydantic_core import to_jsonable_python

from dexmani_real.configs.real import DEFAULT_TASK_NAME, RealConfig
from dexmani_real.datasets.raw.rgbd import camera_metadata
from dexmani_real.datasets.raw.schema import NORMAL_ENDINGS, CollectionSource, validate_task_label
from dexmani_real.experiments.episode import EndReason, Trial
from dexmani_real.experiments.rollout import dagger
from dexmani_real.experiments.rollout.policy import collect_prediction
from dexmani_real.experiments.rollout.results import SessionResult, session_directory
from dexmani_real.experiments.sensors import SensorWorkers
from dexmani_real.geometry import calibration
from dexmani_real.observations.snapshot import SensorChannels
from dexmani_real.paths import CAMERAS_PATH, VR_TRANSFORM_PATH
from dexmani_real.policies.inference import PolicyInference
from dexmani_real.policies.inputs import PolicyInputs
from dexmani_real.policies.preflight import VisionSetup, prepare_vision, resolve_deployment_config
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.commands import OperationCancelled
from dexmani_real.robots.xarm7_xhand import XArm7XHand
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.teleoperators.vr.tracking import VRTeleoperator
from dexmani_real.ui.audio import AudioFeedback, play_wav
from dexmani_real.ui.cli import BackgroundShutdownTimeout, close_runtime
from dexmani_real.ui.keyboard import Keyboard, calibrate_tactile, operator_home
from dexmani_real.utils.io import write_yaml
from dexmani_real.utils.timing import SERVICE_POLL_S

if TYPE_CHECKING:
    from dexmani_real.geometry.camera import CameraSnapshot

logger = logging.getLogger(__name__)


def terminal_action(keys: Sequence[str]) -> tuple[EndReason, str] | None:
    """急停和退出优先。普通停止按键的顺序与录制决定一致。"""
    if "esc" in keys:
        return "estop", "estop"
    if "q" in keys:
        return "quit", "quit"
    for key in keys:
        if key in ("s", "c", "d"):
            return "operator", "discard" if key == "d" else "stop"
    return None


class ExperimentSession:
    max_duration_s: float | None
    extrinsics: Callable[[str], np.ndarray | None] | None

    def __init__(
        self,
        runtime: RealConfig,
        *,
        source: CollectionSource,
        record: bool,
        policy=None,
        output_root=None,
        episodes_dir="episodes",
        task_name=DEFAULT_TASK_NAME,
        vr_transform=VR_TRANSFORM_PATH,
        record_rgbd=True,
        camera_calibration_path=None,
        task_dir=None,
        **inference,
    ):
        demo = source == "teleop"
        if demo != (policy is None):
            raise ValueError("choose a teleop session or provide a policy checkpoint")
        self.demo, self.runtime = demo, runtime
        self.sensors: SensorWorkers | None = None
        self.episode: Trial | None = None
        self.camera_snapshot: CameraSnapshot | None = None
        self.teleoperator: VRTeleoperator | None = None
        self.startup_cancelled = False

        self.model: PolicyInference | None = None
        self.inputs: PolicyInputs | None = None
        self.output_dir: Path | None = None
        self.recording_dir: Path | None = None
        self.source, self.record = source, record
        self.record_rgbd = record and record_rgbd
        self.vr_transform = vr_transform
        self.audio = AudioFeedback() if demo else None
        self.max_duration_s = runtime.run.max_duration_s if not demo or record else None
        if demo:
            runtime.hand.check_rate(runtime.teleop.control_hz)
            self.task_name = task_name
            self.tactile_channels: tuple[str, ...] = TACTILE_CHANNELS if record else ()
            if record:
                validate_task_label(task_name)
                if task_name in {".", ".."} or "/" in task_name or "\\" in task_name or not episodes_dir.strip():
                    raise ValueError("expected a single task name and nonempty episodes_dir")
                if self.max_duration_s is None:
                    raise ValueError("recording requires a finite run.max_duration_s")
                self.recording_dir = Path(episodes_dir).expanduser().resolve() / task_name
            self.teleoperator = VRTeleoperator(runtime, calibration.load_vr_transform(vr_transform))
            self.extrinsics = (
                calibration.load_camera_transforms(camera_calibration_path, serial=runtime.camera.serial, optional=True)
                if self.record_rgbd
                else None
            )
            return

        self.result = SessionResult()
        self.policy = policy
        self.task_dir = task_dir
        self.model_options = dict(
            device=runtime.run.device, seed=runtime.run.seed, action_steps=runtime.execution.action_steps, **inference
        )
        self.camera_calibration_path = (
            Path(camera_calibration_path).expanduser().resolve() if camera_calibration_path is not None else None
        )
        self.output_root = Path(output_root) if output_root is not None else Path.cwd() / "rollouts"

    def run(self, termination_requested: Callable[[], bool] | None = None) -> int:
        """预检不分配控制资源。运行时任何未处理的故障都要先停机再报告。"""
        # 设备进程一直监听启动时的信号。中途替换会让后续停止请求失效。
        if hasattr(self, "motion"):
            raise RuntimeError("控制资源已初始化，请为下一次实验创建新会话")
        self.motion = motion = MotionAuthority(termination_requested=termination_requested)
        # 采集、策略推理及人工接管只提示过流。独立回放、点动和设备检查沿用停机保护。
        motion.hand_safety.warn_only.value = True
        self.startup_epoch = motion.cancel_epoch
        bindings = {
            "s": self.request_end,
            "c": self.request_end,
            "d": lambda: self.request_end(save=False),
            "q": lambda: self.request_end(quit_session=True),
        }
        self.keyboard = Keyboard(motion, bindings=bindings, operation_keys=frozenset({"b", "h", "t"}))
        self.robot = XArm7XHand(self.runtime.arm, self.runtime.hand, motion=motion, check_services=self.check_services)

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
            # 关闭前的异常仍归入未结算的试次，已经上报过的主异常保留首次归因。
            if self.episode is None:
                motion.record_error(errors, "session", exc)
            else:
                self.episode.fail("episode_finalize", exc)
            if isinstance(exc, SystemExit):
                raise
        finally:
            exit_code = self.close(errors)
        return exit_code

    def recording_parameters(self, action_mode: str, *, table_plane=None) -> dict:
        # 关节策略在 VR 接管时同样会使用 IK 和手形重定向。
        runtime = self.runtime
        hand = vars(runtime.hand).copy()
        if runtime.hand.comm_type != "serial":
            hand.pop("baudrate")
        parameters: dict = {"arm": runtime.arm, "hand": hand, "max_duration_s": self.max_duration_s}
        if action_mode == "eef" or self.teleoperator is not None:
            parameters["motion"] = runtime.motion
            parameters["ik_solver"] = runtime.ik.recording_parameters()
            parameters["environment"] = {
                "workspace": runtime.environment.workspace,
                "eef_workspace_tolerance_m": runtime.environment.eef_workspace_tolerance_m,
            }
        if self.camera_snapshot is not None:
            parameters["camera_config"] = runtime.camera
            if self.camera_snapshot.T_xarm_base_from_color is not None and runtime.environment.table_plane_path:
                try:
                    parameters["table_plane_abcd"] = (
                        table_plane if table_plane is not None else runtime.load_pointcloud_plane()
                    )
                except FileNotFoundError:
                    logger.warning("未找到桌面标定。本轮不能导出需要去桌面的点云。")
        if self.teleoperator is not None:
            parameters.update(self.teleoperator.recording_parameters(), vr=runtime.vr)
        return to_jsonable_python(parameters)

    def check_services(self) -> None:
        if self.motion.poll_termination() and self.episode is not None:
            self.episode.stop("SIGTERM")
        self.keyboard.check_health()
        if self.sensors is not None:
            self.sensors.check()

    def begin_episode(self, episode: Trial) -> bool:
        with self.motion.lock:
            if not self.motion.operation_current(episode.epoch):
                return False
            self.motion.stop_signal.set()
            self.episode = episode
            return True

    def request_end(self, *, save=True, quit_session=False) -> None:
        with self.motion.lock:
            if self.episode is not None:
                self.episode.decide_recording(save=save)
            if quit_session:
                self.motion.request_quit()
            else:
                self.motion.request_stop()

    def wait_for_start(self) -> Trial | None:
        """按键唤醒后先服务设备再接纳操作。同批停止键优先，H/T 完成后重新待命。"""
        while self.motion.accepts_operations:
            self.keyboard.allow_start()
            keys = self.keyboard.poll(timeout=SERVICE_POLL_S)
            if not self.motion.accepts_operations:
                break
            self.robot.service_idle()
            if not keys or terminal_action(keys):
                continue
            key = next((key for key in keys if key in self.keyboard.operation_keys), None)
            if key is None or (epoch := self.keyboard.accept_operation()) is None:
                continue
            if self.motion.hand_safety.fault:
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
                trial = Trial(self, epoch, 1 if self.demo else len(self.result.episodes) + 1)
                if not self.begin_episode(trial):
                    continue
                if self.demo:
                    # 同批按下或进入本轮前一直按住的空格也属于本轮。
                    dagger.handle_intervention(trial, [*keys, *self.keyboard.snapshot()])
                return trial
            # 回位和触觉校准都是独立操作，期间仍须立即响应过流。
            self.motion.hand_safety.warn_only.value = False
            try:
                if key == "t":
                    calibrate_tactile(self.robot, epoch, self.poll_operator)
                else:
                    operator_home(self.robot, epoch, poll_operator=self.poll_operator, audio=self.audio)
            finally:
                self.motion.hand_safety.warn_only.value = True
        return None

    def check_background_shutdown(self, devices_closed, errors):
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
        model_close = self.model.close_future if self.model else None
        scene_task = self.inputs.scene_task if self.inputs else None
        if model_close is not None and not model_close.done():
            pending.append("policy model")
        if scene_task is not None and not scene_task.done():
            pending.append("scene projection")
        if pending:
            primary = errors[0][1] if errors else None
            raise BackgroundShutdownTimeout(f"still active: {', '.join(pending)}") from primary

    def check_policy(self) -> None:
        from dexmani_policy.deployment import load_policy

        self._prepare_policy(load_policy(self.policy, **self.model_options))
        print("策略预检通过，未连接设备或执行推理。")

    def _prepare_policy(self, policy) -> VisionSetup:
        info = policy.info
        if self.record:
            validate_task_label(info.task_name)
        self.runtime = resolve_deployment_config(policy, self.runtime)
        self.inputs = PolicyInputs(info, self.runtime, record_rgbd=self.record_rgbd)
        self.tactile_channels = TACTILE_CHANNELS if self.record else tuple(self.inputs.spec.tactile_fields.values())
        self.extrinsics = None
        if self.inputs.needs_extrinsics or self.record_rgbd:
            serial = self.runtime.camera.serial
            self.extrinsics = calibration.load_camera_transforms(
                self.camera_calibration_path, serial=serial, optional=not self.inputs.needs_extrinsics
            )
            if serial is None:
                print("相机序列号未指定，连接设备后再核对外参。")
        self.solver = None
        if info.action_mode == "eef":
            from dexmani_real.kinematics.differential_ik import DifferentialIK

            self.solver = DifferentialIK(self.runtime)
        vision = prepare_vision(self.inputs, self.task_dir)
        if self.source == "dagger_intervention":
            self.teleoperator = VRTeleoperator(
                self.runtime,
                calibration.load_vr_transform(self.vr_transform),
                control_hz=self.runtime.execution.control_hz,
                solver=self.solver,
            )

        execution = self.runtime.execution
        print(
            f"{info.checkpoint_path} ({info.weights}) | {info.task_name} | {info.action_mode} | "
            f"{self.model_options['device']} | 种子 {self.model_options['seed']}\n"
            f"{execution.control_hz:g} Hz | {execution.mode} | 推理 {info.inference_steps} 步 | "
            f"历史 {info.n_obs_steps} 帧 | 预测 {info.future_steps} 步 | 执行 {info.n_action_steps} 步\n"
            f"输入 {', '.join(info.observation_fields)}",
            flush=True,
        )
        return vision

    def start(self) -> None:
        self.keyboard.start()
        if self.demo:
            assert self.audio is not None
            self.audio.start()
            self.start_devices()
            if self.recording_dir is not None:
                self.effective_parameters = self.recording_parameters("eef")
        else:
            print("正在加载策略模型…", flush=True)
            self.check_startup()
            declared = self.runtime.execution
            self.model = PolicyInference()
            policy = self.model.load(self.policy, service=self.check_startup, **self.model_options)
            vision = self._prepare_policy(policy)
            self.output_dir = session_directory(self.output_root)
            self.recording_dir = self.output_dir if self.record else None
            print(
                f"{self.runtime.run.num_episodes} 轮 | 每轮 {self.max_duration_s or '不限'} s | 输出 {self.output_dir}",
                flush=True,
            )
            self.start_devices(vision)
            config = self._run_config(policy, declared, vision)
            self.effective_parameters = config["effective_parameters"]
            write_yaml(config, self.output_dir / "run_config.yaml")
        self.check_startup()
        if self.teleoperator is not None:
            logger.info(
                "空格离合，V 恢复。" if self.demo else "V 接管或交还策略。人工控制时按空格离合暂停，按 V 对齐恢复。"
            )
        print(
            "就绪：B 新段 | S/C 保存结束 | D 丢弃 | Q 保存退出 | Esc 急停退出 | 空闲 H 回位、确认五指无接触后 T 校准触觉。",
            flush=True,
        )

    def start_devices(self, vision: VisionSetup | None = None) -> None:
        runtime, inputs = self.runtime, self.inputs
        vr = self.teleoperator is not None
        needs_camera = inputs.needs_camera if inputs else self.record_rgbd
        if needs_camera or vr:
            channels = SensorChannels(
                camera=runtime.camera if needs_camera else None,
                vr=vr,
                hoi=inputs is not None and inputs.spec.hoi,
                depth_enabled=inputs is None or inputs.depth_enabled,
            )
            self.sensors = SensorWorkers(channels, self.check_startup)
        self.check_startup()
        # 相机和跟踪初始化可能耗时超过关节反馈有效期，设备必须先进入待命。
        self.robot.connect(tactile_channels=self.tactile_channels, record_receipts=self.recording_dir is not None)
        self.robot.stop(mode="standby")
        sensors = self.sensors
        if sensors is None:
            return
        if sensors.channels.camera is not None:
            camera = self.camera_snapshot = sensors.start_camera(runtime.camera, self.extrinsics)
            if inputs is not None:
                assert vision is not None
                inputs.configure_camera(camera, vision.table_plane)
                if not inputs.stream_camera and not vr:
                    sensors.shutdown(self.motion)
                    self.sensors = None
                    return
                if vision.hoi is not None:
                    sensors.start_hoi(camera, vision.hoi, runtime.camera.fps)
        if vr:
            sensors.start_vr(runtime.vr, hand_enabled=runtime.hand.enabled)

    def check_startup(self) -> None:
        if not self.robot.connected:
            self.check_services()
        else:
            self.robot.service_idle()
        if not self.motion.operation_current(self.startup_epoch):
            raise OperationCancelled("startup cancelled")

    def _run_config(self, policy, declared_execution, vision: VisionSetup) -> dict:
        info = policy.info
        parameters = dict(
            vars(info),
            policy_name=policy.policy_name,
            training_action_steps=policy.training_action_steps,
            global_step=policy.global_step,
        )
        assert self.inputs is not None
        training_processing = parameters.pop("data_processing")
        effective_parameters = {
            "policy": parameters,
            "execution": to_jsonable_python(self.runtime.execution),
            "acquisition": {
                "rgb": self.inputs.stream_camera,
                "depth": self.inputs.depth_enabled,
                "tactile_channels": list(self.tactile_channels),
                "paired_visual_source": self.inputs.spec.cloud_field,
            },
            "seed": self.model_options["seed"],
            "device": self.model_options["device"],
            **self.recording_parameters(info.action_mode, table_plane=vision.table_plane),
            "actual_processing": vision.processing,
        }
        camera = self.camera_snapshot
        has_extrinsics = camera is not None and camera.T_xarm_base_from_color is not None
        return {
            "declared_execution": to_jsonable_python(declared_execution),
            "effective_parameters": effective_parameters,
            "training_processing": training_processing,
            "camera_calibration_path": str(self.camera_calibration_path or CAMERAS_PATH) if has_extrinsics else None,
            "effective_camera": camera_metadata(camera) if camera is not None else None,
            "table_plane_path": (
                str(calibration.resolve_table_plane_path(self.runtime.environment.table_plane_path))
                if vision.table_plane is not None
                else None
            ),
            "num_episodes": self.runtime.run.num_episodes,
            "recording_source": self.source if self.record else None,
            "record_rgbd": self.record_rgbd,
            "task_dir": str(vision.hoi.directory) if vision.hoi is not None else None,
        }

    def play_recording_feedback(self, episode: Trial):
        """仅在正常收尾后播放保存或丢弃提示。"""
        recorder = episode.recorder
        if self.audio is None or recorder is None or self.motion.estop_request:
            return
        completion = recorder.completion
        if completion is None or episode.reason not in NORMAL_ENDINGS:
            return
        if episode.save_recording is False:
            self.audio.play("discard")
        elif completion.raw["status"] == "published" and completion.raw["recording_truncated_reason"] is None:
            self.audio.play("save")

    def run_episodes(self):
        motion = self.motion
        remaining = self.runtime.run.num_episodes
        while (trial := self.wait_for_start()) is not None:
            if not trial.demo:
                self.result.episodes.append(trial.result)
            trial.run()
            if not trial.demo:
                if trial.result.started_utc is not None:
                    remaining -= 1
                if remaining == 0 or trial.result.prediction_stall:
                    motion.request_quit()
                    break
                collect_prediction(trial, trial.service_between_episodes)
                if trial.result.discarded_prediction_error:
                    motion.request_quit()
                    break
                if self.model is None or not self.model.idle:
                    break
            if not trial.finish_recording():
                break
            self.poll_operator()
            if not motion.accepts_operations:
                break
            self.episode = None
            if trial.demo:
                self.play_recording_feedback(trial)
            else:
                trial.report()
                self.result.save(self.output_dir, estop=motion.estop_request)
            print("B 新轮 | H 回位 | Q 退出", flush=True)

    def poll_operator(self, *, timeout=0):
        signals = self.keyboard.poll(timeout=timeout)
        if not signals:
            return False
        trial = self.episode
        if action := terminal_action(signals):
            if trial is not None:
                trial.stop(action[1], reason=action[0])
            if action[0] == "estop" and self.audio is not None:
                self.audio.play("emergency")
            return True
        if trial is not None:
            dagger.handle_intervention(trial, signals)
        return False

    def close(self, errors) -> int:
        """停设备后再收回在途结果。模型和报告故障都不能让 Raw 写线程失去结束信号。"""
        motion = self.motion
        episode = self.episode
        try:
            devices_closed = False
            with motion.cleanup_stage(errors, "device_shutdown"):
                device_errors = close_runtime(motion, self.robot, sensors=self.sensors, keyboard=self.keyboard)
                for stage, error in device_errors:
                    motion.record_error(errors, stage, error)
                devices_closed = not device_errors
            if self.inputs is not None:
                with motion.cleanup_stage(errors, "scene_close"):
                    self.inputs.close()
            if self.model is not None:
                with motion.cleanup_stage(errors, "model_close"):
                    self.model.close(on_interrupt=lambda exc: motion.record_error(errors, "model_wait", exc))
                if episode is None:
                    with motion.cleanup_stage(errors, "model_load"):
                        self.model.collect()
            if episode is not None and not episode.demo:
                try:
                    collect_prediction(episode)
                    # 超时任务由 model_close 单独报告，不覆盖已保存的人工纠正结果。
                    if self.model is not None and not self.model.idle and not episode.result.prediction_stall:
                        episode.fail("model_pending", RuntimeError("model still running at shutdown"))
                except BaseException as exc:  # noqa: BLE001 — 关闭前的预测故障仍归属末轮。
                    episode.fail("episode_finalize", exc)
        finally:
            if episode is not None:
                with motion.cleanup_stage(errors, "recording_finalize"):
                    episode.close_recording(errors)
                with motion.cleanup_stage(errors, "reporting"):
                    if episode.demo:
                        if not errors and not episode.errors:
                            self.play_recording_feedback(episode)
                    else:
                        episode.report()
            if self.audio is not None:
                if motion.estop_request or errors or (episode and episode.errors):
                    with motion.cleanup_stage(errors, "audio_feedback"):
                        self.audio.play("emergency")
                with motion.cleanup_stage(errors, "audio_close"):
                    self.audio.close()

        # 设备或模型关闭时可能再次抛出同一个异常，优先保留试次归因。
        trial = episode.errors if episode is not None else []
        reported = {id(error) for _, error in trial}
        errors = [(stage, error) for stage, error in errors if id(error) not in reported]
        with motion.cleanup_stage(errors, "reporting"):
            for stage, error in trial + errors:
                logger.error("session %s failed", stage, exc_info=error)

        if self.demo:
            failures = trial + errors
            self.check_background_shutdown(devices_closed, failures)
            if not failures and motion.quit_requested and not motion.estop_request and not self.startup_cancelled:
                play_wav("操作结束.wav")
            return int(
                not motion.quit_requested
                or motion.estop_request
                or any(stage != "audio_close" or not isinstance(exc, Exception) for stage, exc in failures)
            )
        self.result.finish(errors, estop=motion.estop_request, startup_cancelled=self.startup_cancelled)
        try:
            self.result.save(self.output_dir, estop=motion.estop_request)
        except BaseException as exc:
            motion.record_error(errors, "results_write", exc)
            with motion.cleanup_stage(errors, "reporting"):
                logger.exception("policy results_write failed")
            self.result.finish(errors, estop=motion.estop_request, startup_cancelled=self.startup_cancelled)

        self.check_background_shutdown(devices_closed, trial + errors)
        for _, error in errors + trial:
            if isinstance(error, SystemExit):
                raise error
        return int(self.result.termination_reason in {"estop", "failed"})
