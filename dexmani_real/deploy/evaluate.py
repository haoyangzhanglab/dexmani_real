"""管理模型、设备与多轮策略实验。"""

import logging
from dataclasses import asdict
from pathlib import Path
from typing import cast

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
from dexmani_real.runtime.lifecycle import check_background_shutdown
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
            if not episode.finish_recording():
                break
            episode.finish_model_task(episode.service_between_episodes)
            self.poll_operator()
            if not motion.accepts_operations:
                break  # 退出或急停，最终关闭负责本段结果。
            result = episode.snapshot_result()
            self.episode = None
            self.result.save(self.output_dir, estop=motion.estop_request)
            result.log()
            if motion.accepts_operations:
                print(
                    "停止流程已完成；本轮观测历史与动作计划已清空。检查上方结束原因及录制结果后按 B 开始新轮，按需 H 回初始位；Q 退出。",
                    flush=True,
                )

    def poll_operator(self, *, timeout=0) -> None:
        signals, _ = self.keyboard.poll(timeout=timeout)
        episode = self.episode
        if not signals or episode is None:
            return
        if action := terminal_action(signals):
            episode.stop("operator input", reason=action[0])
        elif "v" in signals:
            episode.toggle_intervention()

    def _load_policy(self) -> None:
        """加载检查点并在连接设备前确定控制周期和必需的观测。"""
        self.model = PolicyWorker()
        info = self.model.load(self.policy, service=self.check_startup, **self.model_options)
        if self.record_raw:
            validate_task_label(info.task_name)
        self.runtime = resolve_deployment_config(info, self.runtime)
        self.inputs = PolicyInputs(info, self.runtime, record_raw=self.record_raw)
        self.solver = IKSolver(self.runtime) if info.action_mode == "eef" else None

    def start(self) -> None:
        """按模型需求装配一次资源，每段只更新序号和操作授权。"""
        print("正在加载策略模型…", flush=True)
        self.keyboard.start()
        self.check_startup()
        declared_execution = self.runtime.execution
        self._load_policy()
        info = self.inputs.info
        vision = prepare_vision(self.inputs, self.runtime, self.task_dir)

        if self.output_root is not None:
            self.output_dir = session_directory(self.output_root)
        parameters = self._policy_parameters(info)
        self.print_experiment(parameters)

        self.start_devices(vision)
        if self.teleoperator is not None:
            logger.info("V 切换策略/人工控制；只录制人工干预。")

        self.recording_dir = self.output_dir if self.record_raw else None
        if self.output_dir is not None:
            # 实际相机参数在设备启动后才可用。
            self.effective_parameters = {
                **parameters,
                **self.recording_parameters(info.action_mode),
                "actual_processing": vision.processing,
            }
            payload = {
                "declared_execution": asdict(declared_execution),
                "effective_parameters": self.effective_parameters,
                "training_processing": info.data_processing,
                **self._calibration_metadata(vision.table_plane),
                "num_episodes": self.num_episodes,
                "record_raw": self.record_raw,
                "task_dir": str(vision.hoi.directory) if vision.hoi is not None else None,
            }
            write_yaml(payload, self.output_dir / "run_config.yaml")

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
                control_hz=1 / cast(float, runtime.execution.control_dt_s),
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

    def _calibration_metadata(self, table_plane):
        """只归档实际使用的相机外参和桌面标定路径。"""
        camera = self.camera_snapshot
        has_extrinsics = camera is not None and camera.T_xarm_base_from_color is not None
        return {
            "camera_calibration_path": str(self.camera_calibration_path or CAMERAS_PATH) if has_extrinsics else None,
            "effective_camera": camera_metadata(camera) if camera is not None else None,
            "table_plane_path": (
                str(resolve_table_plane_path(self.runtime.environment.table_plane_path))
                if table_plane is not None
                else None
            ),
        }

    def _policy_parameters(self, info):
        """终端、运行配置和 Raw 共用同一份已解析的策略参数。"""
        used = {key: value for key, value in asdict(self.runtime.execution).items() if value is not None}
        if not self.inputs.needs.hoi:
            used.pop("hoi_max_age_s")
        parameters = {
            "policy": {key: value for key, value in vars(info).items() if key != "data_processing"},
            "execution": used,
            "seed": self.model_options["seed"],
            "device": self.model_options["device"],
        }
        if self.dagger_vr_transform is not None:
            parameters["dagger_hand_anchor"] = {
                "max_tip_displacement_m": ANCHOR_STABILITY_M,
                "stable_intervals": ANCHOR_STABLE_INTERVALS,
            }
        return parameters

    def print_experiment(self, parameters):
        policy, execution = parameters["policy"], parameters["execution"]
        print(
            f"模型：{policy['checkpoint_path']} ({policy['weights']}) | {policy['action_mode']} | "
            f"推理步数 {policy['inference_steps']} | {parameters['device']} | 种子 {parameters['seed']}"
        )
        print(
            f"执行：{execution['mode']} | {1 / execution['control_dt_s']:g} Hz | 每段最多 {execution['action_steps']} 步 | "
            f"输入 {', '.join(policy['observation_fields'])}"
        )
        for key, label in (
            ("prefetch_steps", "预取步数"),
            ("rtc_guidance_cap", "RTC 引导上限"),
            ("hoi_max_age_s", "HOI 最大年龄 (s)"),
        ):
            if key in execution:
                print(f"{label}：{execution[key]}")
        print(
            f"评估：{self.num_episodes or '不限'} 轮 | 每轮 {self.max_duration_s or '不限'} s | 输出 {self.output_dir or '仅终端'}"
        )

    def close(self, errors):
        motion = self.motion
        episode = self.episode
        recorder = episode.recorder if episode is not None else None

        try:
            devices_closed = self.close_session(errors)
        finally:
            if self.model is not None:
                with motion.cleanup_stage(errors, "model_close"):
                    self.model.close(on_interrupt=lambda exc: motion.record_error(errors, "model_wait", exc))
                # 即使模型释放超时，也要收回已经完成的预测、加载或预热故障。
                try:
                    if episode is not None:
                        episode.poll_prediction()
                    self.model.finish_preparation()
                except BaseException as exc:  # noqa: BLE001 — 收尾故障归入对应试次。
                    self.record_failure(errors, "model_load", exc)

        trial, errors = self.split_errors(errors)
        with motion.cleanup_stage(errors, "reporting"):
            if episode is not None:
                episode.snapshot_result().log()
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

        check_background_shutdown(
            devices_closed, recorder, trial + errors, model_close=self.model.close_future if self.model else None
        )
        for _, error in errors + trial:
            if isinstance(error, SystemExit):
                raise error
        return int(self.result.termination_reason in {"estop", "failed"})
