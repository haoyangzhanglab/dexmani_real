"""管理模型、设备与多轮策略实验。"""

import logging
from dataclasses import asdict
from pathlib import Path

from dexmani_real.configs.calibration_io import load_vr_transform, resolve_table_plane_path
from dexmani_real.configs.deploy import DEFAULT_MAX_DURATION_S, DEFAULT_NUM_EPISODES, resolve_budget
from dexmani_real.configs.real import RealConfig
from dexmani_real.control.ik import IKSolver
from dexmani_real.deploy.dagger import ANCHOR_STABILITY_M, ANCHOR_STABLE_INTERVALS
from dexmani_real.deploy.inputs import PolicyInputs
from dexmani_real.deploy.model_interface import PolicyWorker
from dexmani_real.deploy.preflight import VisionSetup, prepare_vision, resolve_deployment_config
from dexmani_real.deploy.results import SessionResult, session_directory
from dexmani_real.deploy.rollout import PolicyRollout
from dexmani_real.deploy.vision import run_hoi_worker, run_pointcloud_worker
from dexmani_real.devices.commands import OperationCancelled
from dexmani_real.paths import CAMERAS_PATH
from dexmani_real.runtime.session import ExperimentSession, terminal_action
from dexmani_real.runtime.streams import SensorWorkers
from dexmani_real.storage.schema import camera_metadata, validate_task_label
from dexmani_real.teleop.teleoperator import VRTeleoperator
from dexmani_real.teleop.tracker import start_vr
from dexmani_real.utils.io import write_yaml

logger = logging.getLogger(__name__)


class PolicySession(ExperimentSession):
    """指定 dagger_vr_transform 时开启人工接管，只录制人工干预。"""

    episode: PolicyRollout | None

    def __init__(
        self,
        runtime: RealConfig,
        policy,
        *,
        weights=None,
        inference_steps=None,
        output_root=None,
        device="cuda:0",
        seed=0,
        max_duration_s: float | None = DEFAULT_MAX_DURATION_S,
        num_episodes=DEFAULT_NUM_EPISODES,
        record_raw=False,
        camera_calibration_path=None,
        task_dir=None,
        dagger_vr_transform: str | Path | None = None,
    ):
        self.num_episodes, self.max_duration_s = resolve_budget(num_episodes, max_duration_s)
        super().__init__(runtime)
        self.policy = policy
        self.model_options = {"weights": weights, "inference_steps": inference_steps, "device": device, "seed": seed}
        self.task_dir = task_dir
        self.camera_calibration_path = (
            Path(camera_calibration_path).expanduser().resolve() if camera_calibration_path is not None else None
        )
        self.dagger_vr_transform = dagger_vr_transform
        self.record_raw = record_raw or dagger_vr_transform is not None
        if output_root is None and self.record_raw:
            output_root = Path.cwd() / "rollouts"
        self.output_root = Path(output_root) if output_root is not None else None
        self.output_dir: Path | None = None

        self.model: PolicyWorker | None = None
        self.result = SessionResult()

    def run_episodes(self):
        motion = self.motion
        remaining = self.num_episodes
        while (epoch := self.wait_for_start()) is not None:
            episode = PolicyRollout(self, index=len(self.result.episodes) + 1, epoch=epoch)
            if not self.begin_episode(episode):
                continue
            self.result.episodes.append(episode.result)
            episode.run()
            # 保存所有尝试，只有实际进入控制的试次占用评测轮数。
            if remaining is not None and episode.result.started_utc is not None:
                remaining -= 1
                if remaining == 0:
                    motion.request_quit()
                    break
            if not self._settle_episode(episode):
                break
            self.result.save(self.output_dir, estop=motion.estop_request)
            if motion.accepts_operations:
                print("B 新轮 | H 回位 | Q 退出", flush=True)

    def _settle_episode(self, episode: PolicyRollout, *, closing=False) -> bool:
        """每轮只生成一次结果。段间等待可中断，退出时设备与写盘已由 close_session 收尾。"""
        if not closing and not episode.finish_recording():
            return False
        try:
            episode.collect_model_task(None if closing else episode.service_between_episodes)
        except BaseException as exc:
            if not closing:
                raise
            # 末轮仍要把释放模型前完成的推理故障记入本轮。
            episode.fail("episode_finalize", exc)
        if not closing:
            self.poll_operator()
            if not self.motion.accepts_operations:
                return False
            self.episode = None  # 录制与模型均已处置，后续报告失败不重复写入本轮。
        episode.snapshot_result().log()
        return True

    def poll_operator(self, *, timeout=0) -> None:
        signals, _ = self.keyboard.poll(timeout=timeout)
        episode = self.episode
        if not signals or episode is None:
            return
        if action := terminal_action(signals):
            episode.stop("operator input", reason=action[0])
        elif "v" in signals:
            episode.toggle_intervention()

    def start(self) -> None:
        """加载检查点并在连接设备前确定控制周期和必需的观测。"""
        print("正在加载策略模型…", flush=True)
        self.keyboard.start()
        self.check_startup()
        declared_execution = self.runtime.execution
        self.model = PolicyWorker()
        info = self.model.load(self.policy, service=self.check_startup, **self.model_options)
        if self.record_raw:
            validate_task_label(info.task_name)
        self.runtime = resolve_deployment_config(info, self.runtime)
        self.inputs = PolicyInputs(info, self.runtime, record_raw=self.record_raw)
        self.solver = IKSolver(self.runtime) if info.action_mode == "eef" else None
        vision = prepare_vision(self.inputs, self.task_dir)

        if self.output_root is not None:
            self.output_dir = session_directory(self.output_root)
        execution = {
            key: value
            for key, value in asdict(self.runtime.execution).items()
            if value is not None and (key != "hoi_max_age_s" or self.inputs.hoi)
        }
        schedule = " | ".join(f"{key}={value}" for key, value in execution.items() if key != "control_dt_s")
        print(
            f"{info.checkpoint_path} ({info.weights}) | {info.action_mode} | {info.inference_steps} 步推理 | "
            f"{self.model_options['device']} | 种子 {self.model_options['seed']}\n"
            f"{self.runtime.execution.control_hz:g} Hz | {schedule}\n"
            f"输入 {', '.join(info.observation_fields)} | "
            f"{self.num_episodes or '不限'} 轮 | 每轮 {self.max_duration_s or '不限'} s | 输出 {self.output_dir or '仅终端'}",
            flush=True,
        )

        self.start_devices(vision)
        if self.teleoperator is not None:
            logger.info("V 切换策略/人工控制；只录制人工干预。")

        self.recording_dir = self.output_dir if self.record_raw else None
        self._save_config(declared_execution, execution, vision)

        self.check_startup()
        print(
            "就绪：B 新段 | S/C 保存结束 | D 丢弃 | Q 保存退出 | Esc 急停退出 | 空闲 H 回位、确认五指无接触后 T 校准触觉。",
            flush=True,
        )

    def start_devices(self, vision: VisionSetup) -> None:
        inputs = self.inputs
        runtime = self.runtime
        if self.dagger_vr_transform is not None:
            self.teleoperator = VRTeleoperator(
                runtime,
                load_vr_transform(self.dagger_vr_transform),
                control_hz=runtime.execution.control_hz,
                solver=self.solver,
            )
        if inputs.camera_config is not None:
            channels = inputs.make_channels(vr=self.teleoperator is not None)
            self.sensors = SensorWorkers(channels, self.check_startup)
        self.check_startup()
        self.robot.connect(tactile_channels=inputs.tactile_channels)
        # 后续初始化可能阻塞超过反馈 TTL；保持停止，由有界观测等待接纳新帧。
        self.robot.stop()

        if self.sensors is None:
            return

        sensors = self.sensors
        camera = self.camera_snapshot = sensors.start_camera(
            runtime.camera, self.camera_calibration_path, extrinsics=inputs.extrinsics
        )
        inputs.configure_camera(camera)
        if not inputs.stream_camera:
            sensors.shutdown(self.motion)
            self.sensors = None
            return
        if vision.hoi is not None:
            sensors.start("hoi", run_hoi_worker, camera, vision.hoi)
        elif inputs.scene_cloud is not None:
            sensors.start("pointcloud", run_pointcloud_worker, inputs.scene_cloud, camera, vision.table_plane)
        if self.teleoperator is not None:
            start_vr(sensors, self.teleoperator, runtime.vr)

    def check_startup(self) -> None:
        if not self.robot.connected:
            self.check_services()
        else:
            self.robot.service_idle()
        if not self.motion.operation_current(self.startup_epoch):
            raise OperationCancelled("startup cancelled")

    def _save_config(self, declared_execution, execution: dict, vision: VisionSetup) -> None:
        """设备启动后归档实际标定。Raw 复用同一份生效参数。"""
        if self.output_dir is None:
            return
        info = self.inputs.info
        self.effective_parameters = {
            "policy": {key: value for key, value in vars(info).items() if key != "data_processing"},
            "execution": execution,
            "acquisition": {
                "rgb": self.inputs.stream_camera,
                "depth": self.inputs.depth_enabled,
                "tactile_channels": list(self.inputs.tactile_channels),
                "paired_visual_source": self.inputs.cloud_field,
            },
            "seed": self.model_options["seed"],
            "device": self.model_options["device"],
            **self.recording_parameters(info.action_mode),
            "actual_processing": vision.processing,
        }
        if self.teleoperator is not None:
            self.effective_parameters["dagger_hand_anchor"] = {
                "max_tip_displacement_m": ANCHOR_STABILITY_M,
                "stable_intervals": ANCHOR_STABLE_INTERVALS,
            }
        camera = self.camera_snapshot
        has_extrinsics = camera is not None and camera.T_xarm_base_from_color is not None
        payload = {
            "declared_execution": asdict(declared_execution),
            "effective_parameters": self.effective_parameters,
            "training_processing": info.data_processing,
            "camera_calibration_path": str(self.camera_calibration_path or CAMERAS_PATH) if has_extrinsics else None,
            "effective_camera": camera_metadata(camera) if camera is not None else None,
            "table_plane_path": (
                str(resolve_table_plane_path(self.runtime.environment.table_plane_path))
                if vision.table_plane is not None
                else None
            ),
            "num_episodes": self.num_episodes,
            "record_raw": self.record_raw,
            "task_dir": str(vision.hoi.directory) if vision.hoi is not None else None,
        }
        write_yaml(payload, self.output_dir / "run_config.yaml")

    def close(self, errors):
        motion = self.motion
        episode = self.episode

        try:
            devices_closed = self.close_session(errors)
        finally:
            if self.model is not None:
                with motion.cleanup_stage(errors, "model_close"):
                    self.model.close(on_interrupt=lambda exc: motion.record_error(errors, "model_wait", exc))
                if episode is None:
                    with motion.cleanup_stage(errors, "model_load"):
                        self.model.collect()
            if episode is not None:
                with motion.cleanup_stage(errors, "reporting"):
                    self._settle_episode(episode, closing=True)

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
            devices_closed, trial + errors, model_close=self.model.close_future if self.model else None
        )
        for _, error in errors + trial:
            if isinstance(error, SystemExit):
                raise error
        return int(self.result.termination_reason in {"estop", "failed"})
