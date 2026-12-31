from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from itertools import count
from pathlib import Path
import yaml
from pydantic_core import to_jsonable_python
from dexmani_real.calibration.io import load_camera_transforms, load_pointcloud_plane, load_vr_transform
from dexmani_real.configs.real import RealConfig
from dexmani_real.datasets.raw.schema import NORMAL_ENDINGS, validate_task_label
from dexmani_real.experiments import RECORD_MODES
from dexmani_real.experiments.interactive import KeyboardSession, standby_operation
from dexmani_real.experiments.rollout.episode import Trial
from dexmani_real.experiments.sensors import SensorWorkers, camera_request
from dexmani_real.geometry.camera import CAMERA_SNAPSHOT, CameraSnapshot
from dexmani_real.kinematics import build_ik
from dexmani_real.object_tracking.online import run_hoi_worker
from dexmani_real.observations.streams import SensorChannels
from dexmani_real.policies.deployment import FunctionPolicy, prepare_deployment
from dexmani_real.policies.inference import PolicyInference, check_inference, load_session_policy
from dexmani_real.policies.inputs import PolicyInputs
from dexmani_real.robots.errors import OperationCancelled
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.robots.xhand.tactile_calibration import TactileCalibration
from dexmani_real.teleop.stream import run_vr
from dexmani_real.teleop.tracking import VRTeleoperator
from dexmani_real.ui.audio import play_wav
from dexmani_real.utils import SERVICE_POLL_S, error_detail, logger, reject_if, require, utc_now
from dexmani_real.utils.io import atomic_file, write_json
from dexmani_real.utils.processes import BackgroundShutdownTimeout, TerminationCheck

class ExperimentSession(KeyboardSession):
    """跨轮持有设备和策略，每次开始时创建独立的 Trial。"""

    operation_keys = frozenset("bht")

    def __init__(
        self,
        runtime: RealConfig,
        *,
        source: str,
        record: str | None,
        no_tactile: bool = False,
        policy: str | Path | FunctionPolicy | None = None,
        task_dir=None,
        task_name=None,
        output=None,
    ):
        self.runtime = runtime
        self.source = source
        self.demo = source == "teleop"
        require(policy is None if self.demo else bool(policy), "示教无需模型，策略运行需要指定策略")

        modes = RECORD_MODES[source]
        if record is None:
            record = modes[0]
        require(record in modes, f"{source} requires record in {modes}")
        self.record = None if record == "none" else record

        self.model: PolicyInference | None = None
        self.inputs: PolicyInputs | None = None
        self.sensors: SensorWorkers | None = None
        self.camera_snapshot: CameraSnapshot | None = None
        self.teleoperator: VRTeleoperator | None = None
        self.episode: Trial | None = None
        self.output_dir: Path | None = None
        self.recording_dir: Path | None = None
        self.audio = ThreadPoolExecutor(1, thread_name_prefix="audio") if self.demo else None

        self.policy = policy
        self.task_dir, self.task_name = task_dir, task_name
        self.output_root = Path(output or ("episodes" if self.demo else "rollouts")).expanduser().resolve()

        self.tactile_channels = (
            TACTILE_CHANNELS if self.record and runtime.hand.enabled and not no_tactile else ()
        )
        if not self.tactile_channels:
            self.operation_keys = frozenset("bh")

        self.episodes: list[dict] = []
        self.errors: list[tuple[str, BaseException]] = []
        self.started_utc = utc_now()

        if self.demo and self.record:
            validate_task_label(task_name)
            reject_if(task_name in (".", "..") or "/" in task_name or "\\" in task_name, "expected a single task name")
            require(runtime.run.max_duration_s != "none", "recording requires a finite run.max_duration_s")
            self.recording_dir = self.output_root / task_name

    def check(self) -> int:
        """离线准入与预热。此路径不创建键盘监听或设备进程。"""
        require(not self.demo, "离线策略预检需要策略")
        policy = load_session_policy(self.policy, self.runtime)
        self.prepare(policy)
        check_inference(policy, self.runtime)
        print("策略预检通过，未连接设备或发送动作。")
        return 0

    def run(self, termination_requested: TerminationCheck | None = None) -> int:
        stop_actions = {key: partial(self.request_end, key) for key in "scdq"}
        motion = self.setup(termination_requested, stop_actions=stop_actions)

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

        shortcuts = ["B 开始", "S/C 停止并保存 | D 丢弃" if self.record else "S/C/D 停止"]
        if self.tactile_channels:
            shortcuts.append("T 提前清零（每轮 B 自动清零，需五指无接触）")
        if self.teleoperator:
            shortcuts.extend(("V 恢复" if self.demo else "V 接管/恢复/交还", "空格离合"))
        print(" | ".join([*shortcuts, "H 回位", "Q 退出", "Esc 急停"]))

    def prepare(self, policy) -> None:
        """--check 和启动共用准入路径，加载配置和标定时不接触设备。"""
        if policy:
            self._prepare_policy(policy)
        else:
            self.control_hz = self.runtime.teleop.control_hz
            self.period_ns = self.runtime.control_period_ns(self.control_hz)

        runtime, inputs = self.runtime, self.inputs
        request = camera_request(self.record, inputs.spec if inputs else None)
        self.camera_request = request
        self.camera_output = request.output if request else "off"

        streams = "none"
        if request and request.output != "snapshot":
            streams = "RGB-D" if request.depth else "RGB"
        print(f"camera_output={self.camera_output} | streams={streams}")

        calibration_root = runtime.environment.calibration_root
        needs_extrinsics = bool(inputs and inputs.spec.needs_extrinsics)
        self.extrinsics = None
        if needs_extrinsics or self.record == "rgbd":
            self.extrinsics = load_camera_transforms(
                calibration_root / "cameras.json",
                serial=runtime.camera.serial,
                optional=not needs_extrinsics,
            )

        use_vr = self.source != "policy_rollout"
        self.solver = None
        if use_vr or (inputs and inputs.info.action_key == "action_ee"):
            self.solver = build_ik(runtime)

        if use_vr:
            self.teleoperator = VRTeleoperator(
                runtime,
                load_vr_transform(calibration_root / "vr_transform.json"),
                self.solver,
                period_ns=self.period_ns,
            )

    def _prepare_policy(self, policy) -> None:
        self.runtime, self.control_hz, self.period_ns = prepare_deployment(policy, self.runtime)
        info = policy.info
        if self.source == "dagger_intervention":
            # 人工接管与策略共用控制时钟，录制段才能按同一周期对齐。
            self.runtime = self.runtime.updated(
                teleop=self.runtime.teleop.updated(control_hz=self.control_hz),
            )

        # 只对检查点补验任务名，函数策略已在构造时校验。
        self.task_name = info.task_name
        is_function = isinstance(policy, FunctionPolicy)
        if self.record and not is_function:
            validate_task_label(self.task_name)
        self.inputs = PolicyInputs(info, self.runtime, task_dir=self.task_dir)

        policy_label = info.policy_name if is_function else (
            f"{info.checkpoint_path} | {info.weights} | inference_steps={info.inference_steps}"
        )
        print(
            f"{policy_label} | {info.task_name} | {info.action_key} | "
            f"{self.runtime.execution.mode} {self.control_hz:g} Hz | action_steps={info.n_action_steps}"
        )

    def start_devices(self) -> None:
        runtime, inputs = self.runtime, self.inputs
        use_vr = self.teleoperator is not None
        request = self.camera_request

        if request or use_vr:
            channels = SensorChannels(
                camera=request.buffer(runtime.camera) if request else None,
                vr=use_vr,
                hoi=bool(inputs and inputs.hoi is not None),
            )
            self.sensors = SensorWorkers(channels, self.check_startup)

        # 相机和跟踪器初始化可能耗时，先让机器人进入待命。
        self.check_startup()
        self.robot.connect(tactile_channels=self.tactile_channels)
        self.robot.stop()
        if not (sensors := self.sensors):
            return

        if request:
            self.camera_snapshot = sensors.start_camera(runtime.camera, request, self.extrinsics)
            if inputs:
                inputs.configure_camera(self.camera_snapshot)
            if inputs and inputs.hoi is not None:
                sensors.start(
                    "hoi", run_hoi_worker, lambda: channels.hoi_ready.value, 120,
                    self.camera_snapshot, inputs.hoi, runtime.camera.fps,
                )

        if vr_stream := channels.vr:
            sensors.start(
                "vr", run_vr, lambda: vr_stream.latest_sequence, 120,
                runtime.vr, runtime.hand.enabled,
            )

    def check_startup(self) -> None:
        service = self.robot.service_idle if self.robot.connected else self.check_services
        service()
        require(self.motion.operation_current(self.epoch), "startup cancelled", OperationCancelled)

    def record_settings(self, policy) -> None:
        runtime = self.runtime
        camera = self.camera_snapshot
        inputs = self.inputs

        excluded_sections = {"jog", "replay", "calibration", "template_sampling"}
        params = runtime.model_dump(exclude=excluded_sections)

        if teleop := self.teleoperator:
            params["vr_to_robot_rotation"] = teleop.rotation.matrix().tolist()
        if inputs and inputs.table_plane is not None:
            params["table_plane_abcd"] = inputs.table_plane
        elif self.record == "rgbd" and camera and camera.T_xarm_base_from_color is not None:
            try:
                params["table_plane_abcd"] = load_pointcloud_plane(runtime)
            except FileNotFoundError:
                logger.warning("未找到桌面标定，无法导出去桌面点云。")

        if policy:
            assert inputs and self.output_dir
            params["acquisition"] = {
                "camera_output": self.camera_output,
                "rgb": self.camera_output in ("clock", "images"),
                "depth": camera is not None and camera.depth is not None,
                "tactile_channels": self.tactile_channels,
                "paired_visual_source": inputs.spec.cloud_field,
            }

            params["policy"] = vars(policy.info).copy()
            training_processing = params["policy"].pop("data_processing")
            params["actual_processing"] = inputs.processing

            report = to_jsonable_python({
                "effective_parameters": params,
                "training_processing": training_processing,
                "recording_source": self.source if self.record else None,
                "record_rgbd": self.record == "rgbd",
                "task_dir": self.task_dir,
                "effective_camera": CAMERA_SNAPSHOT.dump_python(camera, mode="json"),
            })
            with atomic_file(self.output_dir / "run_config.yaml", "w", overwrite=True) as stream:
                yaml.safe_dump(report, stream, allow_unicode=True, sort_keys=False)

            if not self.record:
                return
            params = report["effective_parameters"]
        else:
            params = to_jsonable_python(params)

        self.metadata = {
            "task_label": self.task_name,
            "collection_source": self.source,
            "effective_parameters": params,
        }

    def run_episodes(self) -> None:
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

            if not self.finish_episode(trial):
                return
            self.episode = None
            if self.output_dir:
                self.save_results()

    def wait_for_start(self, index: int) -> Trial | None:
        motion, keys = self.motion, self.keys

        # 触觉偏置只对本次待机中紧接着的启动操作有效。
        pending_calibration = None

        while motion.accepts_operations:
            keys.allow_start()
            events = keys.poll(timeout=SERVICE_POLL_S)
            if not motion.accepts_operations:
                return None
            self.robot.service_idle()

            operation = next((key for key in events if key in keys.operation_keys), None)
            if keys.has_stop(events):
                pending_calibration = None
                continue
            if not operation:
                continue

            epoch = keys.accept_operation()
            if epoch is None:
                continue
            motion.hand_safety.require_ready()
            calibration, pending_calibration = pending_calibration, None

            if operation == "h":
                standby_operation(self.robot, epoch, audio=self.audio)
                keys.poll()  # 回位期间的按键不带入下一轮。
                continue

            if self.tactile_channels and (operation == "t" or calibration is None):
                calibration = self._calibrate_tactile(epoch, events)
                if calibration is None:
                    continue

            if operation == "t":
                pending_calibration = calibration
                continue

            trial = Trial(self, epoch, index, calibration=calibration)
            with motion.lock:
                if not motion.operation_current(epoch):
                    continue
                motion.stop_signal.set()
                self.episode = trial

            if self.demo:
                trial.handle_intervention([*events, *keys.snapshot()])
            return trial
        return None

    def _calibrate_tactile(self, epoch: int, events: list[str]) -> TactileCalibration | None:
        logger.info("正在清零触觉，请保持五指无接触。可按 S 或 Esc 中断。")
        try:
            calibration = self.robot.calibrate_tactile(cancel_epoch=epoch)
        except OperationCancelled as exc:
            if type(exc) is not OperationCancelled or not self.robot.operation_cancelled(epoch):
                raise
            return None
        finally:
            # 清零期间短按并松开的离合不会出现在按键快照里。
            events.extend(self.keys.poll())

        if not self.motion.operation_current(epoch):
            return None
        if calibration is None:
            logger.warning("触觉清零未通过，请确认五指无接触后按 T 重试，或按 B 清零并开始")
        return calibration

    def request_end(self, key: str) -> None:
        with self.motion.lock:
            # 第一次停止决定是否保存，随后按 Q 退出也不改变本轮选择。
            if self.episode and self.episode.save_recording is None:
                self.episode.save_recording = key != "d"
            self.motion.request_stop(quit_session=key == "q")

    def poll_operator(self, *, timeout: float = 0) -> None:
        events = self.keys.poll(timeout=timeout)
        trial = self.episode
        if not trial or not events:
            return

        if "esc" in events:
            trial.stop("estop", reason="estop")
        elif "q" in events:
            trial.stop("quit", reason="quit")
        elif self.keys.has_stop(events):
            trial.stop("discard" if trial.save_recording is False else "stop", reason="operator")
        else:
            trial.handle_intervention(events)

    def check_services(self) -> None:
        if self.motion.poll_termination() and self.episode is not None:
            self.episode.stop("termination_requested")
        self.keys.check_health()
        if self.sensors:
            self.sensors.check()

    def finish_episode(self, trial: Trial, *, closing: bool = False) -> bool:
        # 轮间等待允许被退出打断。关闭设备后继续同一次等待，写入结果只登记一次。
        if closing:
            self.motion.cleanup(
                self.errors, "episode_finalize", trial.finalize,
                closing=True,
                retry_interrupt=True,
            )
        elif not trial.finalize():
            return False

        raw = trial.recorder and trial.recorder.raw
        if self.output_dir:
            if raw and raw["status"] == "published":
                report: dict[str, object] = {
                    "termination_reason": trial.reason,
                    "episode": f'{raw["path"]}/episode.json',
                }
            else:
                report = trial.summary()

            report.update(
                index=trial.index,
                started_utc=trial.started_utc,
                duration_s=trial.duration_s,
                tactile_calibration=trial.calibration.summary if trial.calibration else None,
                discard_requested=trial.save_recording is False,
                raw=raw,
                errors=[error_detail(*error) for error in trial.errors],
            )
            self.episodes[trial.index - 1:] = [report]

        elif self.audio and raw and trial.reason in NORMAL_ENDINGS and not self.motion.estop_request:
            if trial.save_recording is False:
                self.audio.submit(play_wav, "放弃保存轨迹.wav")
            elif raw["status"] == "published":
                self.audio.submit(play_wav, "成功保存轨迹.wav")
        return True

    def save_results(self, reason=None) -> None:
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

    def close(self, starting: bool) -> int:
        motion = self.motion
        trial = self.episode
        errors = self.errors
        cleanup = partial(motion.cleanup, errors)

        device_errors = cleanup("device_shutdown", self.close_devices, self.sensors)
        errors.extend(device_errors or ())

        for stage, worker in (("scene_close", self.inputs), ("model_close", self.model)):
            if worker:
                cleanup(stage, worker.close)

        if trial:
            cleanup("reporting", self.finish_episode, trial, closing=True)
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
            jobs = (
                self.model and self.model.close_future,
                self.inputs and self.inputs.scene_task,
            )
            pending = (recorder and recorder.writer_timed_out) or any(
                job and not job.done() for job in jobs
            )
            reject_if(pending, "background work unresolved after device shutdown", BackgroundShutdownTimeout)
        return int(bool(all_errors or motion.estop_request))

    def _report_end(self, starting: bool) -> None:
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
