"""管理模型、设备与多轮策略实验。"""

from __future__ import annotations

import logging
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from dexmani_real.calibration.table_plane import (
    load_table_plane,
    resolve_table_plane_path,
)
from dexmani_real.calibration.vr_heading import load_vr_transform
from dexmani_real.config.calibration_data import CAMERAS_PATH
from dexmani_real.config.deployment import (
    DEFAULT_MAX_DURATION_S,
    DEFAULT_NUM_EPISODES,
    resolve_budget,
)
from dexmani_real.config.real import RealConfig
from dexmani_real.control.ik import IKSolver
from dexmani_real.data.raw import (
    camera_metadata,
    robot_recording_parameters,
    validate_task_label,
)
from dexmani_real.data.recorder import format_recording_result
from dexmani_real.deployment.dagger import DaggerRollout
from dexmani_real.deployment.inference import (
    MODEL_SHUTDOWN_TIMEOUT_S,
    PolicyWorker,
)
from dexmani_real.deployment.policy_inputs import ObservationBuilder
from dexmani_real.deployment.preflight import (
    processing_notes,
    resolve_deployment_config,
)
from dexmani_real.deployment.rollout import EpisodeResult, Rollout, utc_now
from dexmani_real.ipc.sensors import SensorChannels
from dexmani_real.perception.hoi import load_hoi_task, prepare_tracking_config
from dexmani_real.perception.pointcloud import pointcloud_metadata
from dexmani_real.robot.commands import OperationCancelled
from dexmani_real.robot.system import Robot
from dexmani_real.robot.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.runtime.keyboard import Keyboard
from dexmani_real.runtime.lifecycle import (
    HOI_READY_TIMEOUT_S,
    POINTCLOUD_READY_TIMEOUT_S,
    SensorWorkers,
    check_background_shutdown,
    close_session,
)
from dexmani_real.runtime.operator_actions import handle_idle_keys, terminal_action
from dexmani_real.runtime.state import RunEndReason, SessionState
from dexmani_real.teleop.tracking import calibrate_hand
from dexmani_real.teleop.vr import VRController
from dexmani_real.utils.io import write_json, write_yaml
from dexmani_real.utils.log import configure_logging, error_detail

if TYPE_CHECKING:
    from dexmani_real.geometry.camera import CameraSnapshot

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


@dataclass(frozen=True, kw_only=True)
class PolicyExperiment:
    """启动后固定的实验资源。各段只借用，设备和模型由会话关闭。"""

    runtime_state: SessionState
    runtime: RealConfig
    robot: Robot
    channels: SensorChannels | None
    model: PolicyWorker
    observations: ObservationBuilder
    solver: IKSolver | None
    max_duration_ns: int | None
    recording_dir: Path | None
    camera_snapshot: CameraSnapshot | None
    effective_parameters: dict
    controller: VRController | None = None


class PolicySession:
    """指定 dagger_vr_transform 时开启人工接管，只录制人工干预。"""

    def __init__(
        self, runtime: RealConfig, policy, *, weights=None, inference_steps=None, output_root=None,
        device="cuda:0", seed=0, max_duration_s: float | None = DEFAULT_MAX_DURATION_S,
        num_episodes=DEFAULT_NUM_EPISODES, record_raw=False, camera_calibration_path=None,
        task_dir=None, dagger_vr_transform: str | Path | None = None,
    ):
        self.num_episodes, self.max_duration_s = resolve_budget(num_episodes, max_duration_s)
        self.runtime = runtime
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

        self.runtime_state = SessionState()
        motion = self.runtime_state.motion
        self.startup_cancel_epoch = motion.cancel_epoch
        self.sensors = SensorWorkers()
        self.keyboard = Keyboard(
            motion=motion,
            bindings={
                "s": motion.request_stop, "c": motion.request_stop,
                "d": self.runtime_state.request_discard, "q": motion.request_quit,
            },
        )
        self.robot: Robot | None = None
        self.model: PolicyWorker | None = None
        self.episode: Rollout | None = None
        self.episodes: list[EpisodeResult] = []
        self.errors: list[dict[str, str]] = []
        self.summary = {"started_utc": utc_now(), "ended_utc": None, "termination_reason": None}

    def run(self, termination_requested=None) -> int:
        configure_logging()
        print("正在加载策略模型…", flush=True)
        motion = self.runtime_state.motion
        motion.termination_requested = termination_requested
        failure: BaseException | None = None
        try:
            try:
                experiment = self.prepare_experiment()
                self.check_startup()
            except OperationCancelled:
                if self.robot is not None:
                    self.robot.check_health()
                if motion.operation_current(self.startup_cancel_epoch):
                    raise
                motion.request_quit()
                self.summary["termination_reason"] = "startup_cancelled"
            else:
                print("就绪：B 新段 | S/C 保存结束 | D 丢弃 | Q 保存退出 | Esc 急停退出 | 空闲 H 回位、确认五指无接触后 T 校准触觉。", flush=True)
                self.run_control_loop(experiment)
                experiment.robot.check_health()
        except KeyboardInterrupt as exc:
            failure = exc
            motion.request_emergency_stop()
        except (Exception, SystemExit) as exc:  # noqa: BLE001 — 会话边界在停机后统一保存故障。
            failure = exc
            motion.stop_signal.set()
        finally:
            exit_code = self.close(failure=failure)
        return exit_code

    def run_control_loop(self, experiment: PolicyExperiment):
        rollout = DaggerRollout if experiment.controller is not None else Rollout
        motion = self.runtime_state.motion
        remaining = self.num_episodes
        while motion.accepts_operations:
            self.keyboard.allow_start()
            cancel_epoch = self.poll_operator()
            experiment.robot.service_idle()
            if motion.estop_request:
                break
            if cancel_epoch is None or not self.runtime_state.begin_trial(cancel_epoch):
                time.sleep(0.005)
                continue
            episode = self.episode = rollout(experiment, index=len(self.episodes) + 1, episode_cancel_epoch=cancel_epoch)
            self.episodes.append(episode.result)
            episode.run(poll_operator=self.poll_operator)
            # 保存所有尝试，只有实际进入控制的试次占用评测轮数。
            if remaining is not None and episode.result.started_utc is not None:
                remaining -= 1
                if remaining == 0:
                    motion.request_quit()
                    break
            if not self.finish_episode(episode):
                break  # 退出或急停，最终关闭负责本段结果。
            self.episode = None
            result = episode.snapshot_result()
            self.save_results()
            self.log_episode(result)
            if motion.accepts_operations:
                print("停止流程已完成；本轮观测历史与动作计划已清空。检查上方结束原因及录制结果后按 B 开始新轮，按需 H 回初始位；Q 退出。", flush=True)

    def finish_episode(self, episode: Rollout) -> bool:
        """停机后回收录制与推理任务，返回是否可以释放当前试次。"""
        model, robot = episode.model, episode.robot
        try:
            if not self.runtime_state.finish_while_stopped(
                episode.recorder, episode.result.termination_reason,
                poll_operator=self.poll_operator, service_feedback=robot.service_feedback,
            ):
                return False
            deadline = time.monotonic() + MODEL_SHUTDOWN_TIMEOUT_S
            while model.future is not None:
                self.poll_operator()
                robot.service_feedback()
                if not self.runtime_state.motion.accepts_operations:
                    return False
                future = model.poll()
                if future is not None:
                    # 停止后只回收任务并传播异常。取消准备时，在途任务可能是预热。
                    future.result()
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("episode model task remains pending")
                time.sleep(0.005)
        except BaseException as exc:
            episode.record_error("episode_finalize", exc)
            raise
        self.poll_operator()
        return self.runtime_state.motion.accepts_operations

    def poll_operator(self, *, timeout=0) -> int | None:
        signals, _ = self.keyboard.poll(timeout=timeout)
        if not signals:
            return None
        if action := terminal_action(signals):
            if self.episode is not None:
                reason, _ = action
                self.episode.stop("operator input", run_end_reason=reason)
            return None
        if self.episode is not None:
            if "v" in signals and isinstance(self.episode, DaggerRollout):
                self.episode.toggle()
            return None
        return handle_idle_keys(signals, self.keyboard, self.robot, self.runtime.environment)

    def prepare_experiment(self) -> PolicyExperiment:
        """按模型需求装配一次资源，每段只更新序号和操作授权。"""
        self.keyboard.start()
        self.check_startup()
        self.model = PolicyWorker()
        info = self.model.load(
            self.policy, weights=self.weights, inference_steps=self.inference_steps,
            device=self.device, seed=self.seed, service=self.check_startup,
        )
        if self.record_raw:
            validate_task_label(info.task_name)
        declared_execution = self.runtime.execution
        runtime = self.runtime = resolve_deployment_config(info, self.runtime)
        observations = ObservationBuilder(info, runtime)
        needs = observations.needs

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
            info.observation_fields, runtime.pointcloud, runtime.hand_pointcloud, table_plane,
        )
        notes = processing_notes(info, actual_processing)
        for note in notes:
            logger.warning("%s", note)

        if self.record_raw or observations.needs_camera:
            runtime.camera.validate()
        solver = IKSolver(runtime) if info.action_mode == "eef" else None
        if self.output_root is not None:
            self.output_dir = session_directory(self.output_root)
        self.print_experiment(info, declared_execution)

        camera, controller = self.start_devices(observations, solver, table_plane=table_plane, hoi_args=hoi_args)
        if controller is not None:
            logger.info("V 切换策略/人工控制；只录制人工干预。")

        parameters = {}
        if self.output_dir is not None:
            parameters = self.recording_parameters(info, camera=camera, controller=controller, hoi_tracking=hoi_tracking)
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
                "table_plane_path": (str(resolve_table_plane_path(runtime.environment.table_plane_path))
                                     if table_plane is not None else None),
                "num_episodes": self.num_episodes, "max_duration_s": self.max_duration_s,
                "record_raw": self.record_raw,
                "task_dir": str(task_dir) if task_dir is not None else None,
            }
            write_yaml(payload, self.output_dir / "run_config.yaml")

        return PolicyExperiment(
            runtime_state=self.runtime_state, runtime=runtime, robot=cast(Robot, self.robot),
            channels=self.sensors.channels, model=self.model, observations=observations, solver=solver, controller=controller,
            max_duration_ns=int(self.max_duration_s * 1e9) if self.max_duration_s is not None else None,
            recording_dir=self.output_dir if self.record_raw else None, camera_snapshot=camera,
            effective_parameters={**parameters, "actual_processing": actual_processing},
        )

    def check_services(self) -> None:
        if self.runtime_state.motion.poll_termination() and self.episode is not None:
            self.episode.stop("SIGTERM", run_end_reason=RunEndReason.QUIT)
        self.keyboard.check_health()
        self.sensors.check()

    def start_devices(self, observations, solver, *, table_plane, hoi_args):
        runtime, needs = self.runtime, observations.needs
        ctx = mp.get_context("spawn")
        controller = None
        if self.dagger_vr_transform is not None:
            controller = VRController(
                runtime, load_vr_transform(self.dagger_vr_transform),
                control_hz=1 / cast(float, runtime.execution.control_dt_s), solver=solver,
            )
        if self.record_raw or observations.needs_camera:
            self.sensors.channels = SensorChannels(
                ctx, camera=runtime.camera, vr=controller is not None, hoi=needs.hoi,
                depth_enabled=self.record_raw or needs.cloud_field is not None,
                pointcloud_num_points=runtime.pointcloud.num_points if needs.cloud_field == "point_cloud" else None,
                include_derived_rgb=needs.cloud_field == "point_cloud" and "rgb" in needs.camera_fields,
            )
        robot = self.robot = Robot(
            runtime.arm, runtime.hand, motion=self.runtime_state.motion,
            check_services=self.check_services,
            hand_tactile_channels=TACTILE_CHANNELS if self.record_raw else needs.required_tactile,
        )

        self.check_startup()
        robot.connect()
        # 后续初始化可能阻塞超过反馈 TTL；保持停止，由有界观测等待接纳新帧。
        robot.stop()

        camera = None
        channels = self.sensors.channels
        if channels is not None:
            needs_extrinsics = needs.cloud_field is not None or "camera_extrinsic" in observations.info.observation_fields
            camera = self.sensors.start_camera(
                ctx, runtime.camera, self.camera_calibration_path, check_startup=self.check_startup,
                extrinsics="required" if needs_extrinsics else "optional" if self.record_raw else None,
            )
            observations.configure_camera(camera)
            if not self.record_raw and not observations.stream_camera:
                self.sensors.shutdown(self.runtime_state.motion)
                self.sensors.channels = None
        if hoi_args is not None:
            from dexmani_real.perception.hoi_worker import run_hoi_worker

            self.sensors.start(
                ctx.Process(name="hoi", target=run_hoi_worker, args=(channels, camera, *hoi_args)),
                ready=lambda: channels.hoi_ready.value, timeout_s=HOI_READY_TIMEOUT_S,
                check_startup=self.check_startup,
            )
        elif needs.cloud_field:
            from dexmani_real.perception.worker import run_pointcloud_worker

            self.sensors.start(
                ctx.Process(
                    name="pointcloud", target=run_pointcloud_worker,
                    args=(channels, runtime.pointcloud, camera, table_plane),
                ),
                ready=lambda: channels.pointcloud_ring.latest_sequence,
                timeout_s=POINTCLOUD_READY_TIMEOUT_S,
                check_startup=self.check_startup,
            )

        if controller is not None:
            self.sensors.start_vr(ctx, runtime.vr, hand_enabled=True, check_startup=self.check_startup)
            calibrate_hand(controller.hand_retargeter, channels,
                           controller.config.vr_stale_threshold_s, self.check_startup)
        self.check_startup()
        return camera, controller

    def check_startup(self) -> None:
        if self.robot is None or not self.robot.connected:
            self.check_services()
        else:
            self.robot.service_idle()
        if not self.runtime_state.motion.operation_current(self.startup_cancel_epoch):
            raise OperationCancelled("startup cancelled")

    def recording_parameters(self, info, *, camera, controller, hoi_tracking):
        """Raw 和 run_config.yaml 共用的生效参数，只记录本轮启用的模态和执行选项。"""
        runtime = self.runtime
        execution = runtime.execution
        used = {
            "mode": execution.mode,
            "control_dt_s": execution.control_dt_s,
            "action_steps": execution.action_steps,
        }
        if execution.mode != "sync":
            used["prefetch_steps"] = execution.prefetch_steps
        if execution.mode == "rtc":
            used["rtc_guidance_cap"] = execution.rtc_guidance_cap

        # VR 接管使用末端控制，关节策略也需归档 IK 和工作空间参数。
        action_mode = "eef" if controller is not None else info.action_mode
        parameters = {
            "policy": {key: value for key, value in vars(info).items() if key != "data_processing"},
            "seed": self.seed, "device": self.device,
            "max_duration_s": self.max_duration_s,
            "execution": used,
            **robot_recording_parameters(runtime, action_mode=action_mode),
        }
        if hoi_tracking is not None:
            used["hoi_max_age_s"] = execution.hoi_max_age_s
            parameters["hoi_tracking"] = asdict(hoi_tracking)
        if camera is not None:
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
    def log_episode(result: EpisodeResult) -> None:
        logger.info("第 %03d 段控制结束\nDuration: %.1f s\nEnd reason: %s\nDetails: %s\nSkipped slots: %d\nInference (ms): %s",
                    result.index, result.duration_s, result.termination_reason,
                    result.termination_details, result.skipped_slots, result.inference_ms)
        level, text = format_recording_result(result.raw)
        logger.log(level, "%s", text)

    def save_results(self):
        if self.output_dir is None:
            return
        payload = dict(self.summary, errors=self.errors,
                       episodes=[vars(result) for result in self.episodes],
                       emergency_stop_requested=self.runtime_state.motion.estop_request)
        write_json(payload, self.output_dir / "session_result.json")

    def close(self, *, failure=None):
        motion = self.runtime_state.motion
        close_errors = [] if failure is None else [("session", failure)]
        episode = self.episode
        recorder = episode.recorder if episode is not None else None
        pending_model_close = None

        def model_wait_interrupted(exc):
            motion.request_emergency_stop()
            close_errors.append(("model_wait", exc))

        try:
            devices_closed, recording_errors = close_session(
                self.runtime_state, self.robot, sensors=self.sensors, keyboard=self.keyboard, errors=close_errors,
                recorder=recorder, reason=episode.result.termination_reason if episode is not None else None,
            )
        finally:
            if self.model is not None:
                with motion.cleanup_stage(close_errors, "model_close"):
                    pending_model_close = self.model.close(on_interrupt=model_wait_interrupted)
                    if pending_model_close is not None:
                        raise TimeoutError(f"model close still pending after {MODEL_SHUTDOWN_TIMEOUT_S:g}s")

        trial_errors = []
        if episode is not None:
            for stage, error in recording_errors:
                episode.fail(stage, error)
            trial_errors = episode.errors
        # 收尾沿用原始故障顺序，汇总时不重复登记已归入试次的错误。
        reported = {id(exc) for _, exc in trial_errors}
        errors = [(stage, exc) for stage, exc in close_errors if id(exc) not in reported]
        with motion.cleanup_stage(errors, "reporting"):
            if episode is not None:
                self.log_episode(episode.snapshot_result())
            for stage, error in trial_errors + errors:
                logger.error("policy %s failed", stage, exc_info=error)

        self.errors.extend(error_detail(stage, error) for stage, error in errors)
        if motion.estop_request:
            self.summary["termination_reason"] = "estop"
        elif self.errors or trial_errors or any(result.errors for result in self.episodes):
            self.summary["termination_reason"] = "failed"
        elif self.summary["termination_reason"] is None:
            self.summary["termination_reason"] = "quit"
        self.summary["ended_utc"] = utc_now()
        try:
            self.save_results()
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                motion.request_emergency_stop()
            errors.append(("results_write", exc))
            self.errors.append(error_detail("results_write", exc))
            with motion.cleanup_stage(errors, "reporting"):
                logger.exception("policy results_write failed")
            self.summary["termination_reason"] = "estop" if motion.estop_request else "failed"

        check_background_shutdown(devices_closed, recorder, close_errors, model_close=pending_model_close)
        for _, error in errors + trial_errors:
            if isinstance(error, SystemExit):
                raise error
        return int(self.summary["termination_reason"] in {"estop", "failed"})
