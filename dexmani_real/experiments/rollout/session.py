"""管理模型、设备与多轮策略实验。"""

import logging
from pathlib import Path

from dexmani_real.configs.io import config_values
from dexmani_real.configs.real import RealConfig
from dexmani_real.datasets.raw.rgbd import camera_metadata
from dexmani_real.datasets.raw.schema import RecordingSource, validate_task_label
from dexmani_real.experiments.rollout import dagger
from dexmani_real.experiments.rollout.policy import PolicyRollout
from dexmani_real.experiments.rollout.results import SessionResult, session_directory
from dexmani_real.experiments.sensors import SensorWorkers
from dexmani_real.experiments.session import ExperimentSession, terminal_action
from dexmani_real.geometry import calibration
from dexmani_real.paths import CAMERAS_PATH
from dexmani_real.policies.inference import PolicyInference
from dexmani_real.policies.inputs import PolicyInputs
from dexmani_real.policies.preflight import VisionSetup, prepare_vision, resolve_deployment_config
from dexmani_real.robots.commands import OperationCancelled
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.utils.io import write_yaml

logger = logging.getLogger(__name__)


class RolloutSession(ExperimentSession):
    """采样选项直接传给 Policy。指定 dagger_vr_transform 时启用人工接管与整轮录制。"""

    episode: PolicyRollout | None

    def __init__(
        self,
        runtime: RealConfig,
        policy,
        *,
        output_root=None,
        record_raw=False,
        record_rgbd=True,
        camera_calibration_path=None,
        task_dir=None,
        dagger_vr_transform: str | Path | None = None,
        **inference,
    ):
        runtime.execution.validate()
        super().__init__(runtime)
        self.policy = policy
        self.max_duration_s = runtime.run.max_duration_s
        self.model_options = dict(
            device=runtime.run.device, seed=runtime.run.seed, action_steps=runtime.execution.action_steps, **inference
        )
        self.task_dir = task_dir
        self.camera_calibration_path = (
            Path(camera_calibration_path).expanduser().resolve() if camera_calibration_path is not None else None
        )
        self.dagger_vr_transform = dagger_vr_transform
        self.recording_source: RecordingSource | None = None
        if dagger_vr_transform is not None:
            self.recording_source = "dagger_intervention"
        elif record_raw:
            self.recording_source = "policy_rollout"
        self.record_rgbd = record_rgbd and self.recording_source is not None
        self.output_root = Path(output_root) if output_root is not None else Path.cwd() / "rollouts"
        self.output_dir: Path | None = None

        self.model: PolicyInference | None = None
        self.inputs: PolicyInputs | None = None
        self.result = SessionResult()

    def check_policy(self) -> None:
        """离线检查与真机共用预检，跳过键盘监听、设备连接和输出目录创建。"""
        from dexmani_policy.deployment import load_policy

        self._prepare_policy(load_policy(self.policy, **self.model_options))
        print("策略预检通过，未连接设备或执行推理。")

    def _prepare_policy(self, policy) -> VisionSetup:
        info = policy.info
        if self.recording_source:
            validate_task_label(info.task_name)
        self.runtime = resolve_deployment_config(policy, self.runtime)
        self.inputs = PolicyInputs(info, self.runtime, record_rgbd=self.record_rgbd)
        self.tactile_channels = (
            TACTILE_CHANNELS if self.recording_source else tuple(self.inputs.spec.tactile_fields.values())
        )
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
        if self.dagger_vr_transform is not None:
            from dexmani_real.teleoperators.vr.vr_teleoperator import VRTeleoperator

            self.teleoperator = VRTeleoperator(
                self.runtime,
                calibration.load_vr_transform(self.dagger_vr_transform),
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
        """加载检查点并在连接设备前确定控制周期和必需的观测。"""
        print("正在加载策略模型…", flush=True)
        self.keyboard.start()
        self.check_startup()
        declared_execution = self.runtime.execution
        self.model = PolicyInference()
        policy = self.model.load(self.policy, service=self.check_startup, **self.model_options)
        vision = self._prepare_policy(policy)
        self.output_dir = session_directory(self.output_root)
        print(
            f"{self.runtime.run.num_episodes or '不限'} 轮 | 每轮 {self.max_duration_s or '不限'} s | 输出 {self.output_dir}",
            flush=True,
        )

        self.start_devices(vision)
        if self.teleoperator is not None:
            logger.info("V 接管或交还策略。人工控制时按空格离合暂停，按 V 对齐恢复。")

        self.recording_dir = self.output_dir if self.recording_source else None
        config = self._run_config(policy, declared_execution, vision)
        self.effective_parameters = config["effective_parameters"]
        write_yaml(config, self.output_dir / "run_config.yaml")

        self.check_startup()
        print(
            "就绪：B 新段 | S/C 保存结束 | D 丢弃 | Q 保存退出 | Esc 急停退出 | 空闲 H 回位、确认五指无接触后 T 校准触觉。",
            flush=True,
        )

    def start_devices(self, vision: VisionSetup) -> None:
        inputs = self.inputs
        runtime = self.runtime
        assert inputs is not None
        if inputs.camera_config is not None or self.teleoperator is not None:
            channels = inputs.make_channels(vr=self.teleoperator is not None)
            self.sensors = SensorWorkers(channels, self.check_startup)
        self.check_startup()
        self.connect_devices(tactile_channels=self.tactile_channels, record_receipts=self.recording_source is not None)
        sensors, camera = self.sensors, self.camera_snapshot
        if sensors is None:
            return
        if camera is not None:
            inputs.configure_camera(camera, vision.table_plane)
            if not inputs.stream_camera and self.teleoperator is None:
                sensors.shutdown(self.motion)
                self.sensors = None
                return
            if vision.hoi is not None:
                sensors.start_hoi(camera, vision.hoi, runtime.camera.fps)
        if self.teleoperator is not None:
            sensors.start_vr(runtime.vr, hand_enabled=runtime.hand.enabled)

    def check_startup(self) -> None:
        if not self.robot.connected:
            self.check_services()
        else:
            self.robot.service_idle()
        if not self.motion.operation_current(self.startup_epoch):
            raise OperationCancelled("startup cancelled")

    def _run_config(self, policy, declared_execution, vision: VisionSetup) -> dict:
        """设备启动后归档实际标定。Raw 复用同一份生效参数。"""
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
            "execution": config_values(self.runtime.execution),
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
            "declared_execution": config_values(declared_execution),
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
            "recording_source": self.recording_source,
            "record_rgbd": self.record_rgbd,
            "task_dir": str(vision.hoi.directory) if vision.hoi is not None else None,
        }

    def run_episodes(self):
        motion = self.motion
        assert self.model is not None
        remaining = self.runtime.run.num_episodes
        while (epoch := self.wait_for_start()) is not None:
            episode = PolicyRollout(self, index=len(self.result.episodes) + 1, epoch=epoch)
            if not self.begin_episode(episode):
                continue
            self.result.episodes.append(episode.result)
            episode.run()
            # 保存所有尝试，只有实际进入控制的试次占用评测轮数。
            if remaining is not None and episode.result.started_utc is not None:
                remaining -= 1
            if remaining == 0 or episode.result.prediction_stall:
                motion.request_quit()
                break
            episode.collect_model_task(episode.service_between_episodes)
            if episode.result.discarded_prediction_error:
                motion.request_quit()
                break
            if not self.model.idle or not episode.finish_recording():
                break
            self.poll_operator()
            if not motion.accepts_operations:
                break
            self.episode = None  # 录制与模型均已处置，报告失败时不重复写入本轮。
            episode.report()
            self.result.save(self.output_dir, estop=motion.estop_request)
            if motion.accepts_operations:
                print("B 新轮 | H 回位 | Q 退出", flush=True)

    def poll_operator(self, *, timeout=0) -> None:
        signals, _ = self.keyboard.poll(timeout=timeout)
        episode = self.episode
        if not signals or episode is None:
            return
        if action := terminal_action(signals):
            episode.stop("operator input", reason=action[0])
        else:
            dagger.handle_intervention(episode, signals)

    def close(self, errors) -> int:
        """停设备后再收回在途结果。模型和报告故障都不能让 Raw 写线程失去结束信号。"""
        motion = self.motion
        episode = self.episode
        try:
            devices_closed = self.close_devices(errors)
            if self.inputs is not None:
                with motion.cleanup_stage(errors, "scene_close"):
                    self.inputs.close()
            if self.model is not None:
                with motion.cleanup_stage(errors, "model_close"):
                    self.model.close(on_interrupt=lambda exc: motion.record_error(errors, "model_wait", exc))
                if episode is None:
                    with motion.cleanup_stage(errors, "model_load"):
                        self.model.collect()
            if episode is not None:
                try:
                    episode.collect_model_task()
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
                    episode.report()

        trial, errors = self.split_errors(errors)
        with motion.cleanup_stage(errors, "reporting"):
            for stage, error in trial + errors:
                logger.error("policy %s failed", stage, exc_info=error)

        self.result.finish(errors, estop=motion.estop_request, startup_cancelled=self.startup_cancelled)
        try:
            self.result.save(self.output_dir, estop=motion.estop_request)
        except BaseException as exc:
            motion.record_error(errors, "results_write", exc)
            with motion.cleanup_stage(errors, "reporting"):
                logger.exception("policy results_write failed")
            self.result.finish(errors, estop=motion.estop_request, startup_cancelled=self.startup_cancelled)

        self.check_background_shutdown(
            devices_closed,
            trial + errors,
            model_close=self.model.close_future if self.model else None,
            scene_task=self.inputs.scene_task if self.inputs else None,
        )
        for _, error in errors + trial:
            if isinstance(error, SystemExit):
                raise error
        return int(self.result.termination_reason in {"estop", "failed"})
