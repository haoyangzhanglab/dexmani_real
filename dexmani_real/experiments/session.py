from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from pydantic_core import to_jsonable_python
from dexmani_real.datasets.raw.rgbd import camera_metadata
from dexmani_real.datasets.raw.schema import NORMAL_ENDINGS, validate_task_label
from dexmani_real.experiments.episode import EndReason, Trial
from dexmani_real.experiments.rollout import dagger
from dexmani_real.experiments.sensors import SensorWorkers
from dexmani_real.geometry import calibration
from dexmani_real.object_tracking.online import run_hoi_worker
from dexmani_real.observations.snapshot import SensorChannels
from dexmani_real.policies.inference import PolicyInference, load_checkpoint
from dexmani_real.policies.inputs import PolicyInputs
from dexmani_real.policies.preflight import VisionSetup, prepare_vision, resolve_deployment_config
from dexmani_real.robots.commands import OperationCancelled
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.teleoperators.vr.stream import run_vr
from dexmani_real.teleoperators.vr.tracking import VRTeleoperator
from dexmani_real.ui.audio import play_wav
from dexmani_real.ui.cli import BackgroundShutdownTimeout, ConfigParser, run_session_cli
from dexmani_real.ui.keyboard import KeyboardSession, standby_operation
from dexmani_real.utils import SERVICE_POLL_S, error_detail, logger, reject_if, require, utc_now
from dexmani_real.utils.io import write_json, write_yaml

STOP_KEYS = {"s", "c", "d", "esc", "q"}

RECORD_MODES = {
    "teleop": ("rgbd", "state", "none"), "policy_rollout": ("none", "state", "rgbd"), "dagger_intervention": ("rgbd", "state"),
}

def run_experiment(description, *, source):
    modes = RECORD_MODES[source]
    parser = ConfigParser(description)
    parser.set_defaults(source=source)
    parser.add_argument("--record", choices=modes, default=modes[0], help="Raw 录制模式，state 不保存图像，默认 %(default)s")
    parser.add_argument("--output", type=Path, help="录制或部署的根目录")
    if source == "teleop":
        parser.add_argument("task_name", help="任务名，用作录制目录名")
    else:
        parser.add_argument("policy", help="可信的模型文件或训练目录")
        parser.add_argument("--task-dir", type=Path, help="使用物体点云时的任务目录")
        parser.mode.add_argument("--check", action="store_true", help="加载检查点并预检，跳过设备与推理")
    with parser.options() as (runtime, options):
        check = options.pop("check", False)
        session = ExperimentSession(runtime, **options)
        if check:
            session.prepare_policy(load_checkpoint(session.policy, runtime))
            print("策略预检通过，未连接设备或执行推理。")
        else:
            raise SystemExit(run_session_cli(session.run))

class ExperimentSession(KeyboardSession):
    operation_keys = frozenset("bht")

    def __init__(self, runtime, *, source, record, policy=None, task_dir=None, task_name=None, output=None):
        self.runtime, self.source = runtime, source
        self.demo = source == "teleop"
        require(policy is None if self.demo else bool(policy), "示教无需模型，策略运行需要指定检查点")
        require(record in RECORD_MODES[source], f"invalid recording mode for {source}")
        self.record, self.record_rgbd = record != "none", record == "rgbd"
        duration = runtime.run.max_duration_s
        self.max_duration_s = None if duration == "none" or (self.demo and not self.record) else duration
        self.model = self.inputs = self.sensors = self.camera_snapshot = self.teleoperator = None
        self.episode: Trial | None = None
        self.output_dir = self.recording_dir = None
        self.audio = ThreadPoolExecutor(1, thread_name_prefix="audio") if self.demo else None
        self.policy, self.task_dir, self.task_name = policy, task_dir, task_name
        self.output_root = Path(output or ("episodes" if self.demo else "rollouts")).expanduser().resolve()
        self.tactile_channels: tuple[str, ...] = TACTILE_CHANNELS if self.record else ()
        self.episodes: list[dict] = []
        self.errors: list[tuple[str, BaseException]] = []
        self.started_utc = utc_now()
        if self.demo and self.record:
            validate_task_label(task_name)
            reject_if(task_name in (".", "..") or "/" in task_name or "\\" in task_name, "expected a single task name")
            require(self.max_duration_s is not None, "recording requires a finite run.max_duration_s")
            self.recording_dir = self.output_root / task_name

    def run(self, termination_requested=None):
        bindings = {k: partial(self.request_end, k) for k in STOP_KEYS - {"esc"}}
        motion = self.setup(termination_requested, bindings)
        motion.hand_safety.warn_only.value = True
        starting = True
        try:
            self.start()
            starting = False
            self.run_episodes()
            self.robot.check_health()
        except BaseException as exc:
            motion.stop_signal.set()
            if self.episode:
                self.episode.fail("episode_finalize", exc)
            elif starting and isinstance(exc, OperationCancelled) and not motion.operation_current(self.epoch):
                motion.request_quit()
            else:
                motion.record_error(self.errors, "session", exc)
            if isinstance(exc, SystemExit):
                raise
        finally:
            result = self.close(starting)
        return result

    def record_settings(self, policy, vision, declared):
        runtime, camera = self.runtime, self.camera_snapshot
        omit = {"jog", "replay", "calibration", "template_sampling", "hoi_repair_window_s"}
        params = {k: v for k, v in vars(runtime).items() if k not in omit}
        params["camera_config"] = params.pop("camera")
        if op := self.teleoperator:
            params["vr_to_robot_rotation"] = op.rotation.as_matrix().tolist()
        if camera and camera.T_xarm_base_from_color is not None:
            try:
                params["table_plane_abcd"] = vision and vision.table_plane or runtime.load_pointcloud_plane()
            except FileNotFoundError:
                logger.warning("未找到桌面标定，无法导出去桌面点云。")
        if not policy:
            self.effective_parameters = to_jsonable_python(params)
            return
        inputs = self.inputs
        assert inputs and self.output_dir
        streams = {"rgb": inputs.stream_camera, "depth": inputs.depth_enabled, "tactile_channels": self.tactile_channels}
        params["acquisition"] = dict(streams, paired_visual_source=inputs.spec.cloud_field)
        info = dict(vars(policy.info), policy_name=policy.policy_name, global_step=policy.global_step)
        info["training_action_steps"] = policy.training_action_steps
        trained = info.pop("data_processing")
        params.update(policy=info, actual_processing=vision.processing)
        self.effective_parameters = to_jsonable_python(params)
        report = {"declared_execution": declared, "effective_parameters": self.effective_parameters}
        report.update(recording_source=self.source if self.record else None, record_rgbd=self.record_rgbd)
        report.update(task_dir=self.task_dir, effective_camera=camera_metadata(camera) if camera else None)
        write_yaml(to_jsonable_python(dict(report, training_processing=trained)), self.output_dir / "run_config.yaml")

    def check_services(self) -> None:
        if self.motion.poll_termination() and self.episode is not None:
            self.episode.stop("SIGTERM")
        self.keys.check_health()
        if self.sensors:
            self.sensors.check()

    def request_end(self, key):
        with self.motion.lock:
            if self.episode and self.episode.save_recording is None:
                self.episode.save_recording = key != "d"
            self.motion.request_stop(quit_session=key == "q")

    def poll_operator(self, *, timeout=0):
        keys = self.keys.poll(timeout=timeout)
        if STOP_KEYS.intersection(keys):
            if self.episode:
                reason: EndReason = "estop" if "esc" in keys else "quit" if "q" in keys else "operator"
                detail = "discard" if self.episode.save_recording is False else "stop"
                self.episode.stop(detail if reason == "operator" else reason, reason=reason)
            return True
        if self.episode and keys:
            dagger.handle_intervention(self.episode, keys)
        return False

    def wait_for_start(self):
        motion, keys = self.motion, self.keys
        while motion.accepts_operations:
            keys.allow_start()
            batch = keys.poll(timeout=SERVICE_POLL_S)
            if not motion.accepts_operations:
                return None
            self.robot.service_idle()
            key = next((k for k in batch if k in keys.operation_keys), None)
            if not key or STOP_KEYS.intersection(batch) or (epoch := keys.accept_operation()) is None:
                continue
            motion.hand_safety.require_ready()
            if key == "b":
                trial = Trial(self, epoch, len(self.episodes) + 1)
                with motion.lock:
                    if not motion.operation_current(epoch):
                        continue
                    motion.stop_signal.set()
                    self.episode = trial
                if self.demo:
                    dagger.handle_intervention(trial, [*batch, *keys.snapshot()])
                return trial
            motion.hand_safety.warn_only.value = False  # HOME 和触觉校准始终启用过流保护。
            try:
                standby_operation(self.robot, epoch, self.poll_operator, self.audio, tactile=key == "t")
            finally:
                motion.hand_safety.warn_only.value = True
        return None

    def prepare_policy(self, policy) -> VisionSetup:
        info = policy.info
        if self.record:
            validate_task_label(info.task_name)
        self.runtime = resolve_deployment_config(policy, self.runtime)
        if self.source == "dagger_intervention":
            teleop = replace(self.runtime.teleop, control_hz=self.runtime.execution.control_hz)
            self.runtime = replace(self.runtime, teleop=teleop)
        self.inputs = PolicyInputs(info, self.runtime, record_rgbd=self.record_rgbd)
        if not self.record:
            self.tactile_channels = tuple(self.inputs.spec.tactile_fields.values())
        self.task_name = info.task_name
        self.configure_sensors()
        vision = prepare_vision(self.inputs, self.task_dir)
        execution = self.runtime.execution
        print(f"{info.checkpoint_path} | {info.task_name} | {info.action_mode} | {info.weights} | {execution.mode} "
              f"{execution.control_hz:g} Hz | action_steps={info.n_action_steps} | inference_steps={info.inference_steps}")
        return vision

    def configure_sensors(self):
        required = self.inputs is not None and self.inputs.needs_extrinsics
        root = self.runtime.environment.calibration_root
        self.extrinsics = self.solver = None
        if required or self.record_rgbd:
            serial = self.runtime.camera.serial
            self.extrinsics = calibration.load_camera_transforms(root / "cameras.json", serial=serial, optional=not required)
        vr = self.demo or self.source == "dagger_intervention"
        eef = self.inputs is not None and self.inputs.info.action_mode == "eef"
        if not (vr or eef):
            return
        from dexmani_real.kinematics.differential_ik import DifferentialIK
        solver = DifferentialIK(self.runtime)
        self.solver = solver if eef else None
        if vr:
            rotation = calibration.load_vr_transform(root / "vr_transform.json")
            self.teleoperator = VRTeleoperator(self.runtime, rotation, solver)

    def start(self) -> None:
        self.keys.start()
        declared, policy, vision = self.runtime.execution, None, None
        if self.demo:
            self.configure_sensors()
        else:
            self.check_startup()
            self.model = PolicyInference()
            policy = self.model.load(self.policy, self.runtime, service=self.check_startup)
            vision = self.prepare_policy(policy)
            name = datetime.now(timezone.utc).strftime("session_%Y%m%d_%H%M%S_%f")
            self.output_dir = self.output_root / name
            self.output_dir.mkdir(parents=True)
            self.recording_dir = self.output_dir if self.record else None
        self.start_devices(vision)
        self.record_settings(policy, vision, declared)
        self.check_startup()
        print("B 开始 | S/C 保存 | D 丢弃 | V 接管/恢复/交还 | 空格离合 | H 回位 | T 校准 | Q 退出 | Esc 急停")

    def start_devices(self, vision: VisionSetup | None) -> None:
        runtime, inputs = self.runtime, self.inputs
        vr = self.teleoperator is not None
        need_camera = inputs.needs_camera if inputs else self.record_rgbd
        if need_camera or vr:
            depth, hoi = (inputs.depth_enabled, inputs.spec.hoi) if inputs else (True, False)
            channels = SensorChannels(camera=runtime.camera if need_camera else None, vr=vr, hoi=hoi, depth_enabled=depth)
            self.sensors = SensorWorkers(channels, self.check_startup)
        self.check_startup()
        self.robot.connect(tactile_channels=self.tactile_channels)  # 相机和跟踪初始化可能超出反馈有效期，先进入待命。
        self.robot.stop()
        sensors = self.sensors
        if sensors is None:
            return
        channels = sensors.channels
        if channels.camera is not None:
            camera = self.camera_snapshot = sensors.start_camera(runtime.camera, self.extrinsics)
            if inputs is not None:
                assert vision is not None
                inputs.configure_camera(camera, vision.table_plane)
                if not inputs.stream_camera and not vr:
                    sensors.shutdown(self.motion)
                    self.sensors = None
                    return
                if vision.hoi is not None:
                    fps, ready = runtime.camera.fps, channels.hoi_ready
                    assert ready is not None
                    sensors.start("hoi", run_hoi_worker, lambda: ready.value, 120, camera, vision.hoi, fps)
        if stream := channels.vr:
            sensors.start("vr", run_vr, lambda: stream.latest_sequence, 120, runtime.vr, runtime.hand.enabled)

    def check_startup(self) -> None:
        service = self.robot.service_idle if self.robot.connected else self.check_services
        service()
        require(self.motion.operation_current(self.epoch), "startup cancelled", OperationCancelled)

    def run_episodes(self):
        remaining = self.runtime.run.num_episodes
        while trial := self.wait_for_start():
            trial.run()
            if self.model is not None:
                remaining -= int(trial.started_utc is not None)
                if not remaining:
                    self.motion.request_quit()
                    return
            if not trial.finalize():
                return
            self.report(trial)
            if self.output_dir:
                self.save_results()
            self.episode = None

    def report(self, trial):
        if self.output_dir:
            self.episodes[trial.index - 1:] = [trial.report()]
        elif self.audio and trial.recorder and trial.reason in NORMAL_ENDINGS and not self.motion.estop_request:
            raw = trial.recorder.raw
            if trial.save_recording is False:
                self.audio.submit(play_wav, "放弃保存轨迹.wav")
            elif raw["status"] == "published" and not raw["recording_truncated_reason"]:
                self.audio.submit(play_wav, "成功保存轨迹.wav")

    def save_results(self, reason=None):
        assert self.output_dir
        report: dict = {"episodes": self.episodes, "started_utc": self.started_utc}
        report["ended_utc"] = utc_now() if reason else None
        report.update(termination_reason=reason, emergency_stop_requested=self.motion.estop_request)
        report["errors"] = [error_detail(stage, exc) for stage, exc in self.errors]
        write_json(report, self.output_dir / "session_result.json")

    def close(self, starting):  # 各项清理独立执行。模型故障不能让 Raw 写线程失去结束信号。
        motion, trial, errors = self.motion, self.episode, self.errors
        cleanup = partial(motion.cleanup_stage, errors)
        closed = False
        with cleanup("device_shutdown"):
            issues = self.close_devices(self.sensors)
            errors.extend(issues)
            closed = not issues
        if self.inputs:
            with cleanup("scene_close"):
                self.inputs.close()
        if self.model:
            with cleanup("model_close"):
                self.model.close()
                if trial is None:
                    self.model.collect()
        if trial:
            with cleanup("episode_finalize"):
                while True:  # 保存决定和截止时间由 recorder 首次收尾时固定。
                    try:
                        trial.finalize(closing=True)
                        break
                    except KeyboardInterrupt as exc:
                        motion.record_error(errors, "recording_wait", exc)
            with cleanup("reporting"):
                self.report(trial)
        trial_errors = trial.errors if trial else []
        if self.audio:
            with cleanup("audio_close"):
                self.audio.shutdown(cancel_futures=True)
        elif self.output_dir:
            reason = "failed" if trial_errors or errors else "startup_cancelled" if starting else "quit"
            with cleanup("results_write"):
                self.save_results("estop" if motion.estop_request else reason)

        failed = trial_errors + errors
        for stage, error in failed:
            logger.error("session %s failed", stage, exc_info=error)
        if self.audio:
            if motion.estop_request or failed:
                play_wav("意外的事情出现了.wav")
            elif motion.quit_requested and not starting:
                play_wav("操作结束.wav")
        recorder = trial and trial.recorder
        pending = [self.model and self.model.close_future, self.inputs and self.inputs.scene_task]
        if closed and ((recorder and recorder.writer_timed_out) or any(job and not job.done() for job in pending)):
            raise BackgroundShutdownTimeout("background work unresolved after device shutdown")
        return int(bool(failed or motion.estop_request))
