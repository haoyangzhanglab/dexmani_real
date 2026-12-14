"""管理模型、设备与多轮策略实验。"""

import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import cast

from dexmani_real.config.calibration import load_table_plane, load_vr_transform, resolve_table_plane_path
from dexmani_real.config.calibration_data import CAMERAS_PATH
from dexmani_real.config.deployment import DEFAULT_MAX_DURATION_S, DEFAULT_NUM_EPISODES, resolve_budget
from dexmani_real.config.real import RealConfig
from dexmani_real.control.ik import IKSolver
from dexmani_real.data.schema import camera_metadata, robot_recording_parameters, validate_task_label
from dexmani_real.deployment.inference import MODEL_SHUTDOWN_TIMEOUT_S, PolicyWorker
from dexmani_real.deployment.observations import PolicyInputs
from dexmani_real.deployment.preflight import processing_notes, resolve_deployment_config
from dexmani_real.deployment.rollout import PolicyRollout, RolloutResult, utc_now
from dexmani_real.perception.hoi import load_hoi_task, prepare_tracking_config
from dexmani_real.perception.online import run_hoi_worker, run_pointcloud_worker
from dexmani_real.perception.pointcloud import pointcloud_metadata
from dexmani_real.robot.commands import OperationCancelled
from dexmani_real.robot.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.runtime.lifecycle import check_background_shutdown
from dexmani_real.runtime.recorder import format_recording_result
from dexmani_real.runtime.session import ExperimentSession, terminal_action
from dexmani_real.sensors.streams import HOI_READY_TIMEOUT_S, POINTCLOUD_READY_TIMEOUT_S, SensorChannels, SensorWorkers
from dexmani_real.teleop.controller import VRController
from dexmani_real.teleop.tracking import calibrate_hand
from dexmani_real.utils.io import write_json, write_yaml
from dexmani_real.utils.log import error_detail

logger = logging.getLogger(__name__)


def session_directory(root: Path) -> Path:
    base = root.expanduser().resolve()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = base / f"session_{stamp}"
    dedup = 1
    while True:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            candidate = base / f"session_{stamp}_{dedup:02d}"
            dedup += 1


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
        self.weights, self.inference_steps = weights, inference_steps
        self.device, self.seed = device, seed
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
        self.episodes: list[RolloutResult] = []
        self.errors: list[dict[str, str]] = []
        self.summary = {"started_utc": utc_now(), "ended_utc": None, "termination_reason": None}

    def collect(self):
        motion = self.motion
        remaining = self.num_episodes
        while (epoch := self.wait_for_start()) is not None:
            episode = PolicyRollout(self, index=len(self.episodes) + 1, epoch=epoch)
            if not self.begin_trial(episode):
                continue
            self.episodes.append(episode.result)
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
                "episode model task", episode.service_between_trials, timeout_s=MODEL_SHUTDOWN_TIMEOUT_S
            )
            self.poll_operator()
            if not motion.accepts_operations:
                break  # 退出或急停，最终关闭负责本段结果。
            result = episode.snapshot_result()
            self.episode = None
            self.save_results()
            self.log_episode(result)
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

    def start(self) -> None:
        """按模型需求装配一次资源，每段只更新序号和操作授权。"""
        print("正在加载策略模型…", flush=True)
        self.keyboard.start()
        self.check_startup()
        self.model = PolicyWorker()
        info = self.model.load(
            self.policy,
            weights=self.weights,
            inference_steps=self.inference_steps,
            device=self.device,
            seed=self.seed,
            service=self.check_startup,
        )
        if self.record_raw:
            validate_task_label(info.task_name)
        declared_execution = self.runtime.execution
        runtime = self.runtime = resolve_deployment_config(info, self.runtime)
        inputs = self.inputs = PolicyInputs(info, runtime, record_raw=self.record_raw)
        needs = inputs.needs

        task_dir = hoi_args = hoi_tracking = None
        table_plane = None
        if needs.hoi:
            if self.task_dir is None:
                raise ValueError("HOI policy requires explicit task_dir (--task-dir)")
            task_dir = Path(self.task_dir).expanduser().resolve()
            template, meshes, prompts = load_hoi_task(task_dir)
            hoi_tracking = prepare_tracking_config(runtime.hoi_tracking, prompts)
            hoi_args = (template, meshes, prompts, hoi_tracking)
        elif needs.cloud_field and runtime.pointcloud.remove_table:
            table_plane = load_table_plane(runtime.environment.table_plane_path)
        actual_processing = pointcloud_metadata(
            info.observation_fields, runtime.pointcloud, runtime.hand_pointcloud, table_plane
        )
        notes = processing_notes(info, actual_processing)
        for note in notes:
            logger.warning("%s", note)

        if inputs.needs_camera:
            runtime.camera.validate()
        self.solver = IKSolver(runtime) if info.action_mode == "eef" else None
        if self.output_root is not None:
            self.output_dir = session_directory(self.output_root)
        self.print_experiment(info, declared_execution)

        self.camera_snapshot, self.controller = self.start_devices(table_plane=table_plane, hoi_args=hoi_args)
        if self.controller is not None:
            logger.info("V 切换策略/人工控制；只录制人工干预。")

        parameters = {}
        if self.output_dir is not None:
            camera = self.camera_snapshot
            parameters = self.recording_parameters(info, hoi_tracking)
            camera_path = None
            if camera is not None and camera.T_xarm_base_from_color is not None:
                camera_path = str(self.camera_calibration_path or CAMERAS_PATH)
            payload = {
                "declared_execution": asdict(declared_execution),
                "effective_parameters": parameters,
                "training_processing": info.data_processing,
                "actual_processing": actual_processing,
                "processing_notes": notes,
                "camera_calibration_path": camera_path,
                "effective_camera": camera_metadata(camera) if camera is not None else None,
                "table_plane_path": (
                    str(resolve_table_plane_path(runtime.environment.table_plane_path))
                    if table_plane is not None
                    else None
                ),
                "num_episodes": self.num_episodes,
                "max_duration_s": self.max_duration_s,
                "record_raw": self.record_raw,
                "task_dir": str(task_dir) if task_dir is not None else None,
            }
            write_yaml(payload, self.output_dir / "run_config.yaml")

        self.recording_dir = self.output_dir if self.record_raw else None
        self.effective_parameters = {**parameters, "actual_processing": actual_processing}
        self.check_startup()
        print(
            "就绪：B 新段 | S/C 保存结束 | D 丢弃 | Q 保存退出 | Esc 急停退出 | 空闲 H 回位、确认五指无接触后 T 校准触觉。",
            flush=True,
        )

    def start_devices(self, *, table_plane, hoi_args):
        inputs = self.inputs
        runtime, needs = self.runtime, inputs.needs
        controller = None
        if self.dagger_vr_transform is not None:
            controller = VRController(
                runtime,
                load_vr_transform(self.dagger_vr_transform),
                control_hz=1 / cast(float, runtime.execution.control_dt_s),
                solver=self.solver,
            )
        if inputs.needs_camera:
            scene_cloud = needs.cloud_field == "point_cloud"
            channels = SensorChannels(
                camera=runtime.camera,
                vr=controller is not None,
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
            return None, None

        sensors = self.sensors
        channels = sensors.channels
        camera = sensors.start_camera(runtime.camera, self.camera_calibration_path, extrinsics=inputs.extrinsics)
        inputs.configure_camera(camera)
        if not inputs.stream_camera:
            sensors.shutdown(self.motion)
            self.sensors = None
            return camera, None
        if hoi_args is not None:
            sensors.start(
                "hoi",
                run_hoi_worker,
                camera,
                *hoi_args,
                ready=lambda: channels.hoi_ready.value,
                timeout_s=HOI_READY_TIMEOUT_S,
            )
        elif needs.cloud_field:
            sensors.start(
                "pointcloud",
                run_pointcloud_worker,
                runtime.pointcloud,
                camera,
                table_plane,
                ready=lambda: channels.pointcloud_ring.latest_sequence,
                timeout_s=POINTCLOUD_READY_TIMEOUT_S,
            )

        if controller is not None:
            sensors.start_vr(runtime.vr, hand_enabled=True)
            calibrate_hand(
                controller.hand_retargeter, channels, controller.config.vr_stale_threshold_s, self.check_startup
            )
        return camera, controller

    def check_startup(self) -> None:
        if not self.robot.connected:
            self.check_services()
        else:
            self.robot.service_idle()
        if not self.motion.operation_current(self.startup_epoch):
            raise OperationCancelled("startup cancelled")

    def recording_parameters(self, info, hoi_tracking):
        """Raw 和 run_config.yaml 共用的生效参数，只记录本轮启用的模态和执行选项。"""
        runtime = self.runtime
        execution = runtime.execution
        used = {"mode": execution.mode, "control_dt_s": execution.control_dt_s, "action_steps": execution.action_steps}
        if execution.mode != "sync":
            used["prefetch_steps"] = execution.prefetch_steps
        if execution.mode == "rtc":
            used["rtc_guidance_cap"] = execution.rtc_guidance_cap

        # VR 接管使用末端控制，关节策略也需归档 IK 和工作空间参数。
        controller = self.controller
        action_mode = "eef" if controller is not None else info.action_mode
        parameters = {
            "policy": {key: value for key, value in vars(info).items() if key != "data_processing"},
            "seed": self.seed,
            "device": self.device,
            "max_duration_s": self.max_duration_s,
            "execution": used,
            **robot_recording_parameters(runtime, action_mode=action_mode),
        }
        if hoi_tracking is not None:
            used["hoi_max_age_s"] = execution.hoi_max_age_s
            parameters["hoi_tracking"] = asdict(hoi_tracking)
        if self.camera_snapshot is not None:
            parameters["camera_config"] = asdict(runtime.camera)
        if controller is not None:
            parameters.update(controller.recording_parameters(), vr=asdict(runtime.vr))
        return parameters

    def print_experiment(self, info, declared_execution):
        execution = self.runtime.execution
        dt = cast(float, execution.control_dt_s)
        prefetch = "" if execution.mode == "sync" else f" | prefetch_steps={execution.prefetch_steps}"
        steps_source = "Checkpoint" if declared_execution.action_steps is None else "RealConfig"
        dt_source = "Checkpoint" if declared_execution.control_dt_s is None else "RealConfig"
        print(
            f"模型：{info.checkpoint_path} ({info.weights}) | inference_steps={info.inference_steps} | "
            f"action_mode={info.action_mode}"
        )
        print(
            f"执行：action_steps={execution.action_steps} ({steps_source}) | "
            f"mode={execution.mode} (RealConfig){prefetch} | "
            f"{1.0 / dt:g} Hz / control_dt_s={dt:g} ({dt_source})"
        )
        duration = f"{self.max_duration_s:g} s" if self.max_duration_s is not None else "直到用户停止或真实失败"
        episodes = self.num_episodes if self.num_episodes is not None else "不限"
        print(f"评估：{episodes} 轮 | 每轮预算 {duration} | 输入：{', '.join(info.observation_fields)}")
        for name, field in (("pointcloud", "point_cloud"), ("hand_pointcloud", "hand_pointcloud")):
            if field in info.observation_fields:
                print(f"{field} (RealConfig): {asdict(getattr(self.runtime, name))}")
        print(f"输出：{self.output_dir}" if self.output_dir is not None else "输出：仅终端")

    @staticmethod
    def log_episode(result: RolloutResult) -> None:
        logger.info(
            "第 %03d 段控制结束\nDuration: %.1f s\nEnd reason: %s\nDetails: %s\nSkipped slots: %d\nInference (ms): %s",
            result.index,
            result.duration_s,
            result.termination_reason,
            result.termination_details,
            result.skipped_slots,
            result.inference_ms,
        )
        level, text = format_recording_result(result.raw)
        logger.log(level, "%s", text)

    def save_results(self):
        if self.output_dir is None:
            return
        payload = dict(
            self.summary,
            errors=self.errors,
            episodes=[vars(result) for result in self.episodes],
            emergency_stop_requested=self.motion.estop_request,
        )
        write_json(payload, self.output_dir / "session_result.json")

    def _summarize(self, errors):
        self.errors = [error_detail(stage, exc) for stage, exc in errors]
        if self.motion.estop_request:
            reason = "estop"
        elif errors or any(result.errors for result in self.episodes):
            reason = "failed"
        else:
            reason = "startup_cancelled" if self.startup_cancelled else "quit"
        self.summary["termination_reason"] = reason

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
                self.log_episode(episode.snapshot_result())
            for stage, error in trial + errors:
                logger.error("policy %s failed", stage, exc_info=error)

        self.summary["ended_utc"] = utc_now()
        self._summarize(errors)
        try:
            self.save_results()
        except BaseException as exc:
            motion.record_error(errors, "results_write", exc)
            with motion.cleanup_stage(errors, "reporting"):
                logger.exception("policy results_write failed")
            self._summarize(errors)

        check_background_shutdown(
            devices_closed, recorder, trial + errors, model_close=self.model.close_future if self.model else None
        )
        for _, error in errors + trial:
            if isinstance(error, SystemExit):
                raise error
        return int(self.summary["termination_reason"] in {"estop", "failed"})
