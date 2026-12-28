from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from itertools import count
from pathlib import Path
import yaml
from pydantic_core import to_jsonable_python
from dexmani_real.datasets.raw.rgbd import camera_metadata
from dexmani_real.datasets.raw.schema import NORMAL_ENDINGS, validate_task_label
from dexmani_real.experiments.episode import Trial
from dexmani_real.experiments.rollout import dagger
from dexmani_real.experiments.sensors import SensorWorkers
from dexmani_real.geometry import calibration
from dexmani_real.object_tracking.online import run_hoi_worker
from dexmani_real.observations.snapshot import SensorChannels
from dexmani_real.policies.inference import PolicyInference, load_checkpoint
from dexmani_real.policies.inputs import PolicyInputs, check_deployment
from dexmani_real.robots.commands import OperationCancelled
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.teleoperators.vr.stream import run_vr
from dexmani_real.teleoperators.vr.tracking import VRTeleoperator
from dexmani_real.ui.audio import play_wav
from dexmani_real.ui.cli import BackgroundShutdownTimeout, ConfigParser, run_session_cli
from dexmani_real.ui.keyboard import KeyboardSession, standby_operation
from dexmani_real.utils import SERVICE_POLL_S, error_detail, logger, reject_if, require, utc_now
from dexmani_real.utils.io import atomic_file, write_json

STOP_KEYS = {"s", "c", "d", "esc", "q"}

RECORD_MODES = {
    "teleop": ("rgbd", "state", "none"),
    "policy_rollout": ("none", "state", "rgbd"),
    "dagger_intervention": ("rgbd", "state"),
}

def run_experiment(description, *, source):
    modes, parser = RECORD_MODES[source], ConfigParser(description)
    parser.set_defaults(source=source)
    parser.add_argument(
        "--record", choices=modes, default=modes[0],
        help="Raw 录制模式，state 不保存图像，默认 %(default)s",
    )
    parser.add_argument("--output", type=Path, help="录制或部署的根目录")
    if source == "teleop":
        parser.add_argument("task_name", help="任务名，用作录制目录名")
    else:
        parser.add_argument("policy", help="可信的模型文件或训练目录")
        parser.add_argument("--task-dir", type=Path, help="使用物体点云时的任务目录")
        parser.mode.add_argument("--check", action="store_true", help="加载检查点并预检，跳过设备与推理")

    runtime, options = parser.options()
    check = options.pop("check", False)
    try:
        session = ExperimentSession(runtime, **options)
    except ValueError as exc:
        parser.error(str(exc))
    if check:
        session.prepare(load_checkpoint(session.policy, runtime))
        print("策略预检通过，未连接设备或执行推理。")
    else:
        raise SystemExit(run_session_cli(session.run))

class ExperimentSession(KeyboardSession):
    operation_keys = frozenset("bht")

    def __init__(
        self, runtime, *, source, record,
        policy=None, task_dir=None, task_name=None, output=None,
    ):
        self.runtime, self.source = runtime, source
        self.demo = source == "teleop"
        require(policy is None if self.demo else bool(policy), "示教无需模型，策略运行需要指定检查点")
        require(record in RECORD_MODES[source], f"invalid recording mode for {source}")
        self.record_mode = record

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
            require(runtime.run.max_duration_s != "none", "recording requires a finite run.max_duration_s")
            self.recording_dir = self.output_root / task_name

    @property
    def record(self) -> bool:
        return self.record_mode != "none"

    @property
    def record_rgbd(self) -> bool:
        return self.record_mode == "rgbd"

    def run(self, termination_requested=None):
        motion = self.setup(termination_requested, {key: partial(self.request_end, key) for key in STOP_KEYS - {"esc"}})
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

    def record_settings(self, policy):
        runtime, camera, inputs = self.runtime, self.camera_snapshot, self.inputs
        omit = {"jog", "replay", "calibration", "template_sampling"}
        params = runtime.model_dump(exclude=omit)
        if teleop := self.teleoperator:
            params["vr_to_robot_rotation"] = teleop.rotation.as_matrix().tolist()
        if inputs and inputs.table_plane is not None:
            params["table_plane_abcd"] = inputs.table_plane
        elif self.record_rgbd and camera and camera.T_xarm_base_from_color is not None:
            try:
                params["table_plane_abcd"] = runtime.load_pointcloud_plane()
            except FileNotFoundError:
                logger.warning("未找到桌面标定，无法导出去桌面点云。")

        if policy:
            assert inputs and self.output_dir
            info = policy.info
            params["acquisition"] = {
                "rgb": self.stream_camera,
                "depth": camera is not None and camera.depth is not None,
                "tactile_channels": self.tactile_channels,
                "paired_visual_source": inputs.spec.cloud_field,
            }
            params["policy"] = dict(
                vars(info),
                policy_name=policy.policy_name,
                global_step=policy.global_step,
                training_action_steps=policy.training_action_steps,
            )

            # 训练时的预处理与本次部署实际使用的参数须能独立核对。
            training_processing = params["policy"].pop("data_processing")
            params["actual_processing"] = inputs.processing
            report = {
                "effective_parameters": params,
                "training_processing": training_processing,
                "recording_source": self.source if self.record else None,
                "record_rgbd": self.record_rgbd,
                "task_dir": self.task_dir,
                "effective_camera": camera_metadata(camera) if camera else None,
            }
            report = to_jsonable_python(report)
            with atomic_file(self.output_dir / "run_config.yaml", "w", overwrite=True) as stream:
                yaml.safe_dump(report, stream, allow_unicode=True, sort_keys=False)
            params = report["effective_parameters"]
        else:
            params = to_jsonable_python(params)

        self.metadata = {
            "task_label": self.task_name,
            "collection_source": self.source,
            "effective_parameters": params,
        }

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

    def poll_operator(self, *, timeout=0) -> None:
        keys, trial = self.keys.poll(timeout=timeout), self.episode
        if not trial or not keys:
            return
        if "esc" in keys:
            trial.stop("estop", reason="estop")
        elif "q" in keys:
            trial.stop("quit", reason="quit")
        elif not STOP_KEYS.isdisjoint(keys):
            trial.stop("discard" if trial.save_recording is False else "stop", reason="operator")
        else:
            dagger.handle_intervention(trial, keys)

    def wait_for_start(self, index: int):
        motion, keys = self.motion, self.keys
        while motion.accepts_operations:
            keys.allow_start()
            key_events = keys.poll(timeout=SERVICE_POLL_S)
            if not motion.accepts_operations:
                return None
            self.robot.service_idle()

            key = next((k for k in key_events if k in keys.operation_keys), None)
            if not key or STOP_KEYS.intersection(key_events) or (epoch := keys.accept_operation()) is None:
                continue
            motion.hand_safety.require_ready()

            if key == "b":
                trial = Trial(self, epoch, index)
                with motion.lock:
                    if not motion.operation_current(epoch):
                        continue
                    motion.stop_signal.set()
                    self.episode = trial
                if self.demo:
                    dagger.handle_intervention(trial, [*key_events, *keys.snapshot()])
                return trial

            standby_operation(self.robot, epoch, audio=self.audio, tactile=key == "t")
            # 停止键已在监听线程撤销授权，待命期间的按键不能启动下一轮。
            keys.poll()
        return None

    def prepare(self, policy):
        """--check 和启动共用准入路径，加载配置和标定时不接触设备。"""
        if policy:
            control_hz, info = check_deployment(policy, self.runtime), policy.info
            if self.source == "dagger_intervention":
                # 人工接管与策略共用控制时钟，录制段才能按同一周期对齐。
                self.runtime = self.runtime.updated(teleop=self.runtime.teleop.updated(control_hz=control_hz))

            self.task_name = info.task_name
            if self.record:
                validate_task_label(self.task_name)
            self.inputs = PolicyInputs(info, self.runtime, task_dir=self.task_dir)
            if not self.record:
                self.tactile_channels = tuple(self.inputs.spec.tactile_fields.values())
            print(
                f"{info.checkpoint_path} | {info.task_name} | {info.action_mode} | {info.weights} | "
                f"{self.runtime.execution.mode} {control_hz:g} Hz | action_steps={info.n_action_steps} | "
                f"inference_steps={info.inference_steps}"
            )

        runtime, inputs = self.runtime, self.inputs
        logger.info(
            "末端允许范围 %s m，Raw %s，触觉 %s",
            runtime.environment.eef_bounds_m.tolist(), self.record_mode,
            self.tactile_channels if runtime.hand.enabled else (),
        )

        calibration_root, needs_extrinsics = (
            runtime.environment.calibration_root,
            bool(inputs and inputs.spec.needs_extrinsics),
        )
        self.extrinsics = self.solver = None
        if needs_extrinsics or self.record_rgbd:
            self.extrinsics = calibration.load_camera_transforms(
                calibration_root / "cameras.json", serial=runtime.camera.serial, optional=not needs_extrinsics,
            )

        use_vr, eef_policy = self.source != "policy_rollout", inputs and inputs.info.action_mode == "eef"
        if use_vr or eef_policy:
            # 无 VR 接管的关节策略无需加载 Pink 和 QP 求解器。
            from dexmani_real.kinematics.differential_ik import DifferentialIK

            solver = DifferentialIK(runtime)
            self.solver = solver if eef_policy else None
            if use_vr:
                self.teleoperator = VRTeleoperator(
                    runtime,
                    calibration.load_vr_transform(calibration_root / "vr_transform.json"),
                    solver,
                )

    def start(self) -> None:
        self.keys.start()
        policy = None
        if not self.demo:
            self.check_startup()
            self.model = PolicyInference()
            policy = self.model.load(self.policy, self.runtime, service=self.check_startup)
        self.prepare(policy)

        if policy:
            self.output_dir = self.output_root / datetime.now(timezone.utc).strftime("session_%Y%m%d_%H%M%S_%f")
            self.output_dir.mkdir(parents=True)
            self.recording_dir = self.output_dir if self.record else None

        self.start_devices()
        if policy or self.record:
            self.record_settings(policy)
        self.check_startup()

        keys = ["B 开始", "S/C 停止并保存 | D 丢弃" if self.record else "S/C/D 停止"]
        if self.teleoperator:
            keys.extend(("V 恢复" if self.demo else "V 接管/恢复/交还", "空格离合"))
        keys.append("H 回位")
        if self.runtime.hand.enabled:
            keys.append("T 触觉校准")
        print(" | ".join([*keys, "Q 退出", "Esc 急停"]))

    def start_devices(self):
        cfg, inputs, use_vr = self.runtime, self.inputs, self.teleoperator is not None
        spec = inputs.spec if inputs else None
        camera = cfg.camera if self.record_rgbd or (spec and spec.needs_camera) else None
        self.stream_camera = self.record_rgbd or bool(spec and spec.camera_clock)
        if camera or use_vr:
            use_depth = self.record_rgbd or bool(spec and spec.needs_depth)
            channels = SensorChannels(camera=camera, vr=use_vr, hoi=bool(spec and spec.hoi), depth_enabled=use_depth)
            self.sensors = SensorWorkers(channels, self.check_startup)

        # 相机和跟踪器初始化可能耗时，先让机器人进入待命。
        self.check_startup()
        self.robot.connect(tactile_channels=self.tactile_channels)
        self.robot.stop()
        if not (sensors := self.sensors):
            return

        if camera:
            self.camera_snapshot = sensors.start_camera(camera, self.extrinsics)
            if inputs:
                inputs.configure_camera(self.camera_snapshot)
                # 只需固定标定参数且没有 VR 时，可以提前关闭传感器进程。
                if not self.stream_camera and not use_vr:
                    sensors.shutdown(self.motion)
                    self.sensors = None
                elif inputs.hoi is not None:
                    sensors.start(
                        "hoi", run_hoi_worker, lambda: channels.hoi_ready.value, 120,
                        self.camera_snapshot, inputs.hoi, camera.fps,
                    )

        if vr_stream := channels.vr:
            sensors.start("vr", run_vr, lambda: vr_stream.latest_sequence, 120, cfg.vr, cfg.hand.enabled)

    def check_startup(self) -> None:
        service = self.robot.service_idle if self.robot.connected else self.check_services
        service()
        require(self.motion.operation_current(self.epoch), "startup cancelled", OperationCancelled)

    def run_episodes(self):
        remaining = self.runtime.run.num_episodes
        # 取消和丢弃不复用轮号，只有已启动的策略轮占用配额。
        for index in count(1):
            trial = self.wait_for_start(index)
            if trial is None:
                return

            self.motion.hand_safety.warn_only.value = True
            try:
                trial.run()
            finally:
                self.motion.hand_safety.warn_only.value = False

            if not self.demo and trial.started_utc is not None:
                remaining -= 1
                if not remaining:
                    return self.motion.request_quit()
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
            elif raw["status"] == "published" and not raw["recording_issue"]:
                self.audio.submit(play_wav, "成功保存轨迹.wav")

    def save_results(self, reason=None):
        assert self.output_dir
        report = {
            "episodes": self.episodes,
            "started_utc": self.started_utc,
            "ended_utc": utc_now() if reason else None,
            "termination_reason": reason,
            "emergency_stop_requested": self.motion.estop_request,
            "errors": [error_detail(*error) for error in self.errors],
        }
        write_json(report, self.output_dir / "session_result.json")

    def _report_end(self, starting):
        motion = self.motion
        if motion.estop_request:
            reason = "estop"
        elif self.errors or (self.episode and self.episode.errors):
            reason = "failed"
        else:
            reason = "startup_cancelled" if starting else "quit"
        if self.audio:
            if reason in ("estop", "failed"):
                play_wav("意外的事情出现了.wav")
            elif reason == "quit" and motion.quit_requested:
                play_wav("操作结束.wav")
        elif self.output_dir:
            motion.cleanup(self.errors, "results_write", self.save_results, reason)

    def close(self, starting):
        motion, trial, errors = self.motion, self.episode, self.errors
        cleanup = partial(motion.cleanup, errors)
        device_errors = cleanup("device_shutdown", self.close_devices, self.sensors)
        errors.extend(device_errors or ())

        for stage, worker in (("scene_close", self.inputs), ("model_close", self.model)):
            if worker:
                cleanup(stage, worker.close)

        if trial:
            cleanup("episode_finalize", trial.finalize, closing=True, retry_interrupt=True)
            cleanup("reporting", self.report, trial)
        elif self.model:
            cleanup("model_collect", self.model.collect)
        if self.audio:
            cleanup("audio_close", self.audio.shutdown, cancel_futures=True)
        self._report_end(starting)

        all_errors = trial.errors + errors if trial else errors
        for stage, error in all_errors:
            logger.error("session %s failed", stage, exc_info=error)

        # cleanup 捕获异常后返回 None，只有空列表才能确认设备已关闭。
        if device_errors == []:
            recorder = trial and trial.recorder
            jobs = (self.model and self.model.close_future, self.inputs and self.inputs.scene_task)
            pending = (recorder and recorder.writer_timed_out) or any(job and not job.done() for job in jobs)
            reject_if(pending, "background work unresolved after device shutdown", BackgroundShutdownTimeout)
        return int(bool(all_errors or motion.estop_request))
