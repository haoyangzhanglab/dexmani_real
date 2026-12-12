"""管理模型、设备与多轮策略实验。"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from dexmani_real.calibration.camera.extrinsics import (
    load_camera_extrinsics,
    load_optional_camera_extrinsics,
)
from dexmani_real.calibration.table_plane import (
    load_table_plane,
    resolve_table_plane_path,
)
from dexmani_real.config.calibration_data import CAMERAS_PATH
from dexmani_real.config.deployment import (
    DEFAULT_MAX_DURATION_S,
    DEFAULT_NUM_EPISODES,
)
from dexmani_real.control.ik import IKSolver
from dexmani_real.data.raw import (
    camera_metadata,
    robot_recording_parameters,
    validate_task_label,
)
from dexmani_real.data.recorder import format_recording_result
from dexmani_real.deployment.dagger import DaggerRollout, prepare_dagger_controller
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
from dexmani_real.runtime.keyboard import TERMINAL_KEYS, Keyboard
from dexmani_real.runtime.lifecycle import (
    POINTCLOUD_READY_TIMEOUT_S,
    BackgroundShutdownTimeout,
    SensorWorkers,
    close_session,
)
from dexmani_real.runtime.operator_actions import calibrate_tactile, operator_home
from dexmani_real.runtime.state import (
    RunEndReason,
    SessionState,
)
from dexmani_real.teleop.tracking import calibrate_hand
from dexmani_real.utils.io import write_json, write_yaml
from dexmani_real.utils.log import configure_logging, error_detail

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyInfo

    from dexmani_real.config.real import RealConfig
    from dexmani_real.geometry.camera import CameraSnapshot
    from dexmani_real.teleop.vr import VRController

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
    policy_info: PolicyInfo
    max_duration_ns: int | None
    recording_dir: Path | None
    camera_snapshot: CameraSnapshot | None
    effective_parameters: dict
    controller: VRController | None = None


class PolicySession:
    """指定 dagger_vr_transform 时开启人工接管，只录制人工干预。"""

    def __init__(
        self, runtime, policy, *, weights=None, inference_steps=None, output_root=None,
        device="cuda:0", seed=0, max_duration_s: float | None = DEFAULT_MAX_DURATION_S,
        num_episodes=DEFAULT_NUM_EPISODES, record_raw=False, camera_calibration_path=None,
        task_dir=None, dagger_vr_transform: str | Path | None = None,
    ):
        # 实验预算在分配会话资源前校验；CLI 和直接 Python 调用共用此入口。
        if max_duration_s is not None:
            if isinstance(max_duration_s, bool):
                raise TypeError("max_duration_s must be a finite positive number or None")
            max_duration_s = float(max_duration_s)
            if not math.isfinite(max_duration_s) or max_duration_s <= 0:
                raise ValueError("max_duration_s must be finite and positive")
        if num_episodes is not None:
            if type(num_episodes) is not int:
                raise TypeError("num_episodes must be a positive integer or None")
            if num_episodes < 1:
                raise ValueError("num_episodes must be a positive integer")
        if camera_calibration_path is not None:
            camera_calibration_path = Path(camera_calibration_path).expanduser().resolve()

        self.runtime, self.policy = runtime, policy
        self.task_dir = task_dir
        self.dagger_vr_transform = dagger_vr_transform
        self.weights, self.inference_steps = weights, inference_steps
        self.device, self.seed = device, seed
        self.max_duration_s, self.num_episodes = max_duration_s, num_episodes
        self.record_raw = record_raw or dagger_vr_transform is not None
        if output_root is None and self.record_raw:
            output_root = Path.cwd() / "rollouts"
        self.output_root = Path(output_root) if output_root is not None else None
        self.output_dir: Path | None = None
        self.camera_calibration_path = camera_calibration_path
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

    def run(self):
        configure_logging()
        print("正在加载策略模型…", flush=True)
        failure: BaseException | None = None
        try:
            try:
                experiment = self.prepare_experiment()
                self.check_startup()
            except OperationCancelled:
                if self.robot is not None:
                    self.robot.check_health()
                if self.runtime_state.motion.operation_current(self.startup_cancel_epoch):
                    raise
                self.runtime_state.motion.request_quit()
                self.summary["termination_reason"] = "startup_cancelled"
            else:
                print("就绪：B 新段 | S/C 保存结束 | D 丢弃 | Q 保存退出 | Esc 急停退出 | 空闲 H 回位、确认五指无接触后 T 校准触觉。", flush=True)
                self.run_control_loop(experiment)
                experiment.robot.check_health()
        except KeyboardInterrupt as exc:
            failure = exc
            self.runtime_state.motion.request_emergency_stop()
        except (Exception, SystemExit) as exc:  # noqa: BLE001 — 会话边界在停机后统一保存故障。
            failure = exc
            self.runtime_state.motion.stop_signal.set()
        finally:
            exit_code = self.close(failure=failure)
        return exit_code

    def run_control_loop(self, experiment: PolicyExperiment):
        rollout = DaggerRollout if experiment.controller is not None else Rollout
        motion = self.runtime_state.motion
        while motion.accepts_operations:
            self.keyboard.allow_start()
            cancel_epoch = self.poll_operator()
            experiment.robot.service_idle()
            if motion.estop_request:
                break
            if cancel_epoch is None or not self.runtime_state.begin_trial(cancel_epoch):
                time.sleep(0.005)
                continue
            try:
                episode = self.episode = rollout(experiment, index=len(self.episodes) + 1, episode_cancel_epoch=cancel_epoch)
            except BaseException:
                self.runtime_state.freeze_trial()
                raise
            self.episodes.append(episode.result)
            episode.run(poll_operator=self.poll_operator)
            # 保存所有尝试，只有实际进入控制的试次占用评测轮数。
            if self.num_episodes is not None and sum(e.started_utc is not None for e in self.episodes) >= self.num_episodes:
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
            if not episode.recording.finish_while_stopped(
                episode.result.termination_reason, poll_operator=self.poll_operator, service_feedback=robot.service_feedback,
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
        stop_keys = TERMINAL_KEYS.intersection(signals)
        if stop_keys:
            if self.episode is not None:
                reason = (RunEndReason.ESTOP if "esc" in stop_keys else
                          RunEndReason.QUIT if "q" in stop_keys else RunEndReason.OPERATOR)
                self.episode.stop("operator input", run_end_reason=reason)
            if "esc" in stop_keys:
                self.runtime_state.motion.request_emergency_stop()
            return None
        if self.episode is not None:
            if "v" in signals and isinstance(self.episode, DaggerRollout):
                self.episode.toggle()
            return None
        signal = next((key for key in signals if key in {"b", "h", "t"}), None)
        epoch = self.keyboard.accept_operation() if signal is not None else None
        if epoch is None or not self.runtime_state.motion.operation_current(epoch):
            return None
        if signal == "b":
            return epoch
        if signal == "h":
            logger.info("正在回初始位…")
            if operator_home(self.robot, self.runtime.environment, epoch):
                logger.info("已回初始位，按 B 开始。")
        else:
            logger.info("正在校准触觉，请保持五指无接触；S/Q/Esc 可中断。")
            calibrate_tactile(self.robot, epoch)
        return None

    def prepare_experiment(self) -> PolicyExperiment:
        """按模型需求装配一次资源，每段只更新序号和操作授权。"""
        self.keyboard.start()
        if not self.startup_allowed():
            raise OperationCancelled("startup cancelled before model load")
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
        parameters = self.recording_parameters(info)
        task_dir = hoi_args = table_plane = None
        if needs.hoi:
            if self.task_dir is None:
                raise ValueError("HOI policy requires explicit task_dir (--task-dir)")
            task_dir = Path(self.task_dir).expanduser().resolve()
            template, meshes, prompts = load_hoi_task(task_dir)
            hoi_tracking = prepare_tracking_config(runtime.hoi_tracking, Path(__file__).resolve().parents[2], prompts)
            hoi_args = (template, meshes, prompts, hoi_tracking)
            parameters["execution"]["hoi_max_age_s"] = runtime.execution.hoi_max_age_s
            parameters["hoi_tracking"] = asdict(hoi_tracking)
        elif needs.cloud_field and runtime.pointcloud.remove_table:
            table_plane = load_table_plane(runtime.environment.table_plane_path)
        actual_processing = pointcloud_metadata(
            info.observation_fields, runtime.pointcloud, runtime.hand_pointcloud, table_plane,
        )
        notes = processing_notes(info, actual_processing)
        for note in notes:
            logger.warning("%s", note)

        camera_mode = None
        if self.record_raw or needs.camera_fields or needs.cloud_field:
            camera_mode = "stream"
        elif "camera_intrinsic" in observations.fields or "camera_extrinsic" in observations.fields:
            camera_mode = "snapshot"
        if camera_mode:
            runtime.camera.validate()
            parameters["camera_config"] = asdict(runtime.camera)
        solver = IKSolver(runtime) if info.action_mode == "eef" else None
        if self.output_root is not None:
            self.output_dir = session_directory(self.output_root)
        self.print_experiment(info, declared_execution)

        camera, controller = self.start_devices(
            observations, solver, camera_mode=camera_mode, table_plane=table_plane, hoi_args=hoi_args,
        )
        if controller is not None:
            parameters.update(controller.recording_parameters(), vr=asdict(runtime.vr))
            logger.info("V 切换策略/人工控制；只录制人工干预。")

        if self.output_dir is not None:
            payload = {
                "effective_parameters": parameters,
                "training_processing": info.data_processing,
                "actual_processing": actual_processing,
                "processing_notes": notes,
                "camera_calibration_path": (str(self.camera_calibration_path or CAMERAS_PATH)
                                            if camera is not None and camera.T_xarm_base_from_color is not None else None),
                "effective_camera": camera_metadata(camera) if camera is not None else None,
                "table_plane_path": (str(resolve_table_plane_path(self.runtime.environment.table_plane_path))
                                     if table_plane is not None else None),
                "num_episodes": self.num_episodes, "max_duration_s": self.max_duration_s,
                "record_raw": self.record_raw,
                "task_dir": str(task_dir) if task_dir is not None else None,
            }
            write_yaml(payload, self.output_dir / "run_config.yaml")

        return PolicyExperiment(
            runtime_state=self.runtime_state, runtime=runtime, robot=cast(Robot, self.robot),
            channels=self.sensors.channels, model=self.model, observations=observations, solver=solver, controller=controller,
            policy_info=info, max_duration_ns=int(self.max_duration_s * 1e9) if self.max_duration_s is not None else None,
            recording_dir=self.output_dir if self.record_raw else None, camera_snapshot=camera,
            effective_parameters={**parameters, "actual_processing": actual_processing},
        )

    def check_services(self) -> None:
        self.keyboard.check_health()
        self.sensors.check()

    def start_devices(self, observations, solver, *, camera_mode, table_plane, hoi_args):
        runtime, needs = self.runtime, observations.needs
        ctx = mp.get_context("spawn")
        use_vr = self.dagger_vr_transform is not None
        if camera_mode:
            self.sensors.channels = SensorChannels(
                ctx, camera=runtime.camera, vr=use_vr, hoi=needs.hoi,
                depth_enabled=self.record_raw or needs.cloud_field is not None,
                pointcloud_num_points=runtime.pointcloud.num_points if needs.cloud_field == "point_cloud" else None,
                include_derived_rgb="rgb" in needs.camera_fields,
            )
        robot = self.robot = Robot(
            runtime.arm, runtime.hand, motion=self.runtime_state.motion,
            check_services=self.check_services,
            hand_tactile_channels=TACTILE_CHANNELS if self.record_raw else needs.required_tactile,
        )

        controller = prepare_dagger_controller(runtime, solver, self.dagger_vr_transform) if use_vr else None
        self.check_startup()
        robot.connect()
        # 后续初始化可能阻塞超过反馈 TTL；保持停止，由有界观测等待接纳新帧。
        robot.stop()
        self.check_startup()

        camera = None
        channels = self.sensors.channels
        if channels is not None:
            load_extrinsics = load_optional_camera_extrinsics if self.record_raw else None
            if needs.cloud_field or "camera_extrinsic" in observations.fields:
                load_extrinsics = load_camera_extrinsics
            camera = self.sensors.start_camera(
                ctx, runtime.camera, self.camera_calibration_path, may_start=self.startup_allowed,
                load_extrinsics=load_extrinsics,
            )
            observations.configure_camera(camera)
            if camera_mode == "snapshot":
                self.sensors.shutdown(self.runtime_state.motion)
                self.sensors.channels = None
        if hoi_args is not None:
            from dexmani_real.perception.hoi_worker import run_hoi_worker

            self.sensors.start(ctx.Process(
                name="hoi", target=run_hoi_worker,
                args=(channels, camera, *hoi_args),
            ), may_start=self.startup_allowed)
            deadline = time.monotonic() + 120
            while True:
                self.check_startup()
                ready = channels.hoi_ready.value
                if time.monotonic() >= deadline:
                    raise TimeoutError("HOI model startup timeout")
                if ready:
                    break
                time.sleep(0.01)
        elif needs.cloud_field:
            from dexmani_real.perception.worker import run_pointcloud_worker

            self.sensors.start(
                ctx.Process(
                    name="pointcloud", target=run_pointcloud_worker,
                    args=(channels, runtime.pointcloud, camera, table_plane),
                ),
                ring=channels.pointcloud_ring,
                timeout_s=POINTCLOUD_READY_TIMEOUT_S,
                may_start=self.startup_allowed,
            )
        self.check_startup()

        if controller is not None:
            def vr_allowed():
                robot.service_idle()
                return self.startup_allowed()

            self.sensors.start_vr(ctx, runtime.vr, hand_enabled=True, may_start=vr_allowed)
            calibrate_hand(controller.hand_retargeter, channels,
                           controller.config.vr_stale_threshold_s, vr_allowed)
            self.check_startup()

        return camera, controller

    def startup_allowed(self) -> bool:
        self.keyboard.check_health()
        return self.runtime_state.motion.operation_current(self.startup_cancel_epoch)

    def check_startup(self):
        if self.robot is None:
            self.keyboard.check_health()
        else:
            self.robot.service_feedback()
        if not self.runtime_state.motion.operation_current(self.startup_cancel_epoch):
            raise OperationCancelled("startup cancelled")

    def recording_parameters(self, info):
        """模型、执行模式和机器人参数。传感配置由 prepare_experiment 按需追加。"""
        runtime = self.runtime
        action_mode = "eef" if self.dagger_vr_transform is not None else info.action_mode
        policy_parameters = asdict(info)
        policy_parameters.pop("data_processing")
        execution = {
            "mode": runtime.execution.mode,
            "control_dt_s": runtime.execution.control_dt_s,
            "action_steps": runtime.execution.action_steps,
        }
        if runtime.execution.mode != "sync":
            execution["prefetch_steps"] = runtime.execution.prefetch_steps
        if runtime.execution.mode == "rtc":
            execution["rtc_guidance_cap"] = runtime.execution.rtc_guidance_cap
        return {
            "policy": policy_parameters,
            "seed": self.seed, "device": self.device,
            "max_duration_s": self.max_duration_s,
            "execution": execution,
            # VR 接管使用末端控制，关节策略也需归档 IK 和工作空间参数。
            **robot_recording_parameters(runtime, action_mode=action_mode),
        }

    def print_experiment(self, info, declared_execution):
        runtime = self.runtime
        dt = cast(float, runtime.execution.control_dt_s)
        print(
            f"模型：{info.checkpoint_path} ({info.weights}) | inference_steps={info.inference_steps} | "
            f"action_mode={info.action_mode}"
        )
        print(
            "执行："
            f"action_steps={runtime.execution.action_steps} "
            f"({'Checkpoint' if declared_execution.action_steps is None else 'RealConfig'}) | "
            f"mode={runtime.execution.mode} (RealConfig) | "
            f"{1.0 / dt:g} Hz / control_dt_s={dt:g} "
            f"({'Checkpoint' if declared_execution.control_dt_s is None else 'RealConfig'})"
        )
        duration = f"{self.max_duration_s:g} s" if self.max_duration_s is not None else "直到用户停止或真实失败"
        print(f"评估：{self.num_episodes if self.num_episodes is not None else '不限'} 轮 | 每轮预算 {duration} | 输入：{', '.join(info.observation_fields)}")
        for name, field in (("pointcloud", "point_cloud"), ("hand_pointcloud", "hand_pointcloud")):
            if field in info.observation_fields:
                print(f"{field} (RealConfig): {asdict(getattr(runtime, name))}")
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
                       episodes=[asdict(result) for result in self.episodes],
                       emergency_stop_requested=self.runtime_state.motion.estop_request)
        write_json(payload, self.output_dir / "session_result.json")

    def close(self, *, failure=None):
        motion = self.runtime_state.motion
        errors = [] if failure is None else [("session", failure)]
        episode = self.episode
        recording = episode.recording if episode is not None else None
        pending_model_close = None

        def model_wait_interrupted(exc):
            motion.request_emergency_stop()
            errors.append(("model_wait", exc))

        try:
            devices_closed, recording_errors = close_session(
                motion, self.robot, sensors=self.sensors, keyboard=self.keyboard, errors=errors,
                recording=recording, reason=episode.result.termination_reason if episode is not None else None,
            )
        finally:
            if self.model is not None:
                with motion.cleanup_stage(errors, "model_close"):
                    pending_model_close = self.model.close(on_interrupt=model_wait_interrupted)
                    if pending_model_close is not None:
                        raise TimeoutError(f"model close still pending after {MODEL_SHUTDOWN_TIMEOUT_S:g}s")

        trial_errors = []
        if episode is not None:
            for stage, error in recording_errors:
                episode.fail(stage, error)
            trial_errors = episode.errors
            # 试次异常可能又被 run 捕获，只保留最初归属。
            reported = {id(exc) for _, exc in trial_errors}
            errors = [(stage, exc) for stage, exc in errors if id(exc) not in reported]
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

        writer_pending = recording is not None and recording.writer_pending
        writer_timed_out = recording is not None and recording.completion is not None and recording.completion.timed_out
        timed_out = []
        if writer_pending and writer_timed_out:
            timed_out.append("recording writer")
        if pending_model_close is not None and not pending_model_close.done():
            timed_out.append("policy model")
        # 仍在排空的 writer 有自己的收尾期限。
        if devices_closed and timed_out and (not writer_pending or writer_timed_out):
            cause = failure or (recording_errors or errors)[0][1]
            raise BackgroundShutdownTimeout(f"still active: {', '.join(timed_out)}") from cause
        for _, error in errors + trial_errors:
            if isinstance(error, SystemExit):
                raise error
        return int(self.summary["termination_reason"] in {"estop", "failed"})
