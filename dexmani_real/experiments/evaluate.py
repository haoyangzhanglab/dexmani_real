"""管理模型、设备与多轮策略实验。"""

import logging
from dataclasses import asdict
from pathlib import Path
from typing import cast

from dexmani_real.config.calibration import load_vr_transform, resolve_table_plane_path
from dexmani_real.config.calibration_data import CAMERAS_PATH
from dexmani_real.config.deployment import DEFAULT_MAX_DURATION_S, DEFAULT_NUM_EPISODES, resolve_budget
from dexmani_real.config.real import RealConfig
from dexmani_real.control.ik import IKSolver
from dexmani_real.data.schema import camera_metadata, validate_task_label
from dexmani_real.experiments.lifecycle import check_background_shutdown
from dexmani_real.experiments.results import SessionResult, session_directory
from dexmani_real.experiments.rollout import PolicyRollout
from dexmani_real.experiments.session import ExperimentSession, terminal_action
from dexmani_real.perception.hoi import load_hoi_task, prepare_tracking_config
from dexmani_real.perception.online import run_hoi_worker, run_pointcloud_worker
from dexmani_real.perception.pointcloud import pointcloud_metadata
from dexmani_real.policy.inference import MODEL_SHUTDOWN_TIMEOUT_S, PolicyWorker
from dexmani_real.policy.inputs import PolicyInputs
from dexmani_real.policy.preflight import processing_notes, resolve_deployment_config
from dexmani_real.robot.commands import OperationCancelled
from dexmani_real.robot.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.sensors.streams import SensorChannels, SensorWorkers
from dexmani_real.teleop.tracking import start_vr
from dexmani_real.teleop.vr import VRTeleoperator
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
            episode.model.wait_for_task(
                "episode model task", episode.service_between_episodes, timeout_s=MODEL_SHUTDOWN_TIMEOUT_S
            )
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
        if self.inputs.needs_camera:
            self.runtime.camera.validate()
        self.solver = IKSolver(self.runtime) if info.action_mode == "eef" else None

    def start(self) -> None:
        """按模型需求装配一次资源，每段只更新序号和操作授权。"""
        print("正在加载策略模型…", flush=True)
        self.keyboard.start()
        self.check_startup()
        declared_execution = self.runtime.execution
        self._load_policy()
        runtime, info, needs = self.runtime, self.inputs.info, self.inputs.needs

        task_dir = hoi_args = hoi_tracking = None
        table_plane = None
        if needs.hoi:
            if self.task_dir is None:
                raise ValueError("HOI policy requires explicit task_dir (--task-dir)")
            task_dir = Path(self.task_dir).expanduser().resolve()
            template, meshes, prompts = load_hoi_task(task_dir)
            hoi_tracking = prepare_tracking_config(runtime.hoi_tracking, prompts)
            hoi_args = (template, meshes, prompts, hoi_tracking)
        elif needs.cloud_field:
            table_plane = runtime.load_pointcloud_plane()
        actual_processing = pointcloud_metadata(
            info.observation_fields, runtime.pointcloud, runtime.hand_pointcloud, table_plane
        )
        notes = processing_notes(info, actual_processing)
        for note in notes:
            logger.warning("%s", note)

        if self.output_root is not None:
            self.output_dir = session_directory(self.output_root)
        self.print_experiment(info)

        self.start_devices(table_plane=table_plane, hoi_args=hoi_args)
        if self.teleoperator is not None:
            logger.info("V 切换策略/人工控制；只录制人工干预。")

        self.recording_dir = self.output_dir if self.record_raw else None
        if self.output_dir is not None:
            parameters = self._policy_parameters(info, hoi_tracking)
            self.effective_parameters = {**parameters, "actual_processing": actual_processing}
            payload = {
                "declared_execution": asdict(declared_execution),
                "effective_parameters": parameters,
                "training_processing": info.data_processing,
                "actual_processing": actual_processing,
                "processing_notes": notes,
                **self._calibration_metadata(table_plane),
                "num_episodes": self.num_episodes,
                "max_duration_s": self.max_duration_s,
                "record_raw": self.record_raw,
                "task_dir": str(task_dir) if task_dir is not None else None,
            }
            write_yaml(payload, self.output_dir / "run_config.yaml")

        self.check_startup()
        print(
            "就绪：B 新段 | S/C 保存结束 | D 丢弃 | Q 保存退出 | Esc 急停退出 | 空闲 H 回位、确认五指无接触后 T 校准触觉。",
            flush=True,
        )

    def start_devices(self, *, table_plane, hoi_args):
        inputs = self.inputs
        runtime, needs = self.runtime, inputs.needs
        if self.dagger_vr_transform is not None:
            self.teleoperator = VRTeleoperator(
                runtime,
                load_vr_transform(self.dagger_vr_transform),
                control_hz=1 / cast(float, runtime.execution.control_dt_s),
                solver=self.solver,
            )
        if inputs.needs_camera:
            scene_cloud = needs.cloud_field == "point_cloud"
            channels = SensorChannels(
                camera=runtime.camera,
                vr=self.teleoperator is not None,
                hoi=needs.hoi,
                depth_enabled=self.record_raw or needs.cloud_field is not None,
                pointcloud_num_points=runtime.pointcloud.num_points if scene_cloud else None,
                include_derived_rgb=scene_cloud and "rgb" in needs.camera_fields,
            )
            self.sensors = SensorWorkers(channels, self.check_startup)
        self.check_startup()
        self.robot.connect(tactile_channels=TACTILE_CHANNELS if self.record_raw else needs.required_tactile)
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
        if hoi_args is not None:
            sensors.start("hoi", run_hoi_worker, camera, *hoi_args)
        elif needs.cloud_field:
            sensors.start("pointcloud", run_pointcloud_worker, runtime.pointcloud, camera, table_plane)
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

    def _policy_parameters(self, info, hoi_tracking):
        """只归档当前调度模式中生效的选项。"""
        execution = self.runtime.execution
        used = asdict(execution)
        if execution.mode == "sync":
            used.pop("prefetch_steps")
        if execution.mode != "rtc":
            used.pop("rtc_guidance_cap")
        params = self.recording_parameters(info.action_mode)
        if hoi_tracking is None:
            used.pop("hoi_max_age_s")
        else:
            params["hoi_tracking"] = asdict(hoi_tracking)
        params.update(
            policy={key: value for key, value in vars(info).items() if key != "data_processing"},
            execution=used,
            seed=self.model_options["seed"],
            device=self.model_options["device"],
        )
        return params

    def print_experiment(self, info):
        execution = self.runtime.execution
        hz = 1 / cast(float, execution.control_dt_s)
        print(f"模型：{info.checkpoint_path} ({info.weights}) | {info.action_mode} | 推理步数 {info.inference_steps}")
        print(
            f"执行：{execution.mode} | {hz:g} Hz | 动作步数 {execution.action_steps} | 输入 {', '.join(info.observation_fields)}"
        )
        if execution.mode != "sync":
            print(f"预取步数：{execution.prefetch_steps}")
        print(
            f"评估：{self.num_episodes or '不限'} 轮 | 每轮 {self.max_duration_s or '不限'} s | 输出 {self.output_dir or '仅终端'}"
        )
        for field in ("point_cloud", "hand_pointcloud"):
            if field in info.observation_fields:
                config = self.runtime.pointcloud if field == "point_cloud" else self.runtime.hand_pointcloud
                print(f"{field} (RealConfig): {asdict(config)}")

    def close(self, errors):
        motion = self.motion
        episode = self.episode
        recorder = episode.recorder if episode is not None else None

        try:
            devices_closed = self.close_session(errors)
        finally:
            if self.model is not None:
                with motion.cleanup_stage(errors, "model_close"):
                    self.model.close(
                        on_interrupt=lambda exc: motion.record_error(errors, "model_wait", exc),
                        on_task_error=lambda exc: self.record_failure(errors, "model_load", exc),
                    )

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
