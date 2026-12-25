import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import numpy as np
from dexmani_real.actions import ACTION_BY_MODE, ACTION_DIMS, action_metadata
from dexmani_real.configs.real import XYZRGB_DIM, ExecutionConfig
from dexmani_real.geometry.camera import CameraSnapshot, camera_features
from dexmani_real.object_tracking.task import HOITrackingTask
from dexmani_real.observations import features
from dexmani_real.observations.alignment import HISTORY_SAMPLES, ObservationUnavailable, align_observation
from dexmani_real.observations.snapshot import CAMERA_TIMESTAMPS, Observation, read_control_state
from dexmani_real.policies.inference import MODEL_SHUTDOWN_TIMEOUT_S, wait_for_task
from dexmani_real.robots.commands import COMMAND_LEASE_NS
from dexmani_real.robots.xhand.feedback import tactile_columns
from dexmani_real.utils import logger, reject_if, require, require_value, same_control_period

def check_policy_layout(policy, runtime) -> None:
    info = policy.info
    key = policy.action_key
    require(key in ACTION_DIMS and ACTION_BY_MODE.get(info.action_mode) == key, f"invalid action mode {info.action_mode}")
    require(info.control_action_dim == ACTION_DIMS[key], f"{key}: invalid action dimension")
    training = info.data_processing
    require(isinstance(training, dict) and training.get(key) == action_metadata(key), f"{key} 动作定义或提交条件不符")
    fields = policy.observation_shapes
    require(fields.keys() <= features.POLICY_OBSERVATIONS,
            f"unsupported modalities: {fields.keys() - features.POLICY_OBSERVATIONS}")
    fixed = features.FIXED_OBSERVATION_SHAPES | {"hand_pointcloud": (runtime.hand_num_points, 3)}
    for name in fixed.keys() & fields.keys():
        require(fields[name] == fixed[name], f"{name}: checkpoint {fields[name]}, Real {fixed[name]}")
    if "point_cloud" in fields:
        shape = fields["point_cloud"]
        reject_if(len(shape) != 2 or shape[-1] not in (3, XYZRGB_DIM), "expected point cloud [N,3] or [N,6]")
        policy.check_point_count(runtime.pointcloud.num_points)
    if (hw := policy.calibrated_rgb_hw) is not None and hw != runtime.camera.image_shape:
        raise ValueError(f"Calibrated RGB requires camera (height, width)={hw}, got {runtime.camera.image_shape}")

def _resolve_execution(info, execution: ExecutionConfig) -> ExecutionConfig:
    mode, prefetch = execution.mode, execution.prefetch_steps
    require(mode != "rtc" or info.supports_rtc, "Policy does not support RTC", NotImplementedError)
    dt = execution.control_dt_s or info.control_dt_s
    require(same_control_period(dt, info.control_dt_s), f"训练周期 {info.control_dt_s:g}s 与部署周期 {dt:g}s 不一致")
    if prefetch is not None:
        # 预取后至少留出一步动作和一拍交接，超出范围时不替实验者改值。
        reject_if(info.future_steps < 3, f"{mode} requires future_steps >= 3 for prediction, execution and handoff")
        maximum = min(info.n_action_steps, info.future_steps - 2)
        reject_if(prefetch > maximum, f"{mode} requires execution.prefetch_steps in [1, {maximum}], got {prefetch!r}")
    return execution.updated(control_dt_s=dt, action_steps=info.n_action_steps)

def resolve_deployment_config(policy, runtime):
    require(runtime.hand.enabled, "Dexterous policy deployment requires hand.enabled=true")
    check_policy_layout(policy, runtime)
    execution = _resolve_execution(policy.info, runtime.execution)
    budget_ns, period_ns = runtime.hand.submission_budget_ns, runtime.control_period_ns(execution.control_hz)
    max_age_ns = round(execution.max_prediction_age_s * 1e9)
    require(period_ns < COMMAND_LEASE_NS, "control_dt_s must fit the arm command lease")
    first_step_ns = budget_ns + (0 if execution.mode == "sync" else period_ns)
    require(max_age_ns > first_step_ns,
            f"max_prediction_age_s must cover first handoff and hand submission (> {first_step_ns/1e9:g}s)")
    logger.info("%s 首步预算 %.2f ms，控制周期 %.2f ms，手部提交预留 %.2f ms，预测最大年龄 %.2f ms", execution.mode, (max_age_ns - first_step_ns) / 1e6,
                period_ns / 1e6, budget_ns / 1e6, max_age_ns / 1e6)
    if execution.prefetch_steps and max_age_ns <= execution.prefetch_steps * period_ns + budget_ns:
        logger.warning("按预取上限等待将耗尽首步提交预算，请核对 prefetch_steps。")
    return runtime.updated(execution=execution)

def check_processing(inputs):
    for name, actual in inputs.processing.items():
        expected = inputs.info.data_processing.get(name)
        require(isinstance(expected, dict), f"{name}: 缺少训练预处理参数")
        if name in inputs.spec.tactile_fields:  # 校准状态在连接后单独核对。
            expected = {k: v for k, v in expected.items() if k not in ("calibrated", "bias_applied", "mixed")}
        require(actual == expected, f"{name}: 训练与实际预处理不一致")

class PolicyInputs:
    def __init__(self, info, runtime, *, task_dir: str | Path | None = None):
        self.info, self.runtime = info, runtime
        self.spec = features.ObservationSpec(info.observation_fields)
        self.features = features.ObservationFeatures(self.spec, runtime)
        self.table_plane = runtime.load_pointcloud_plane() if self.spec.scene else None
        self.processing = self.features.processing_metadata(self.table_plane, rgb_shape=runtime.camera.image_shape)
        self.hoi = None
        if self.spec.hoi:
            if task_dir is None:
                raise ValueError("HOI policy requires --task-dir")
            self.hoi = HOITrackingTask(task_dir, runtime)
            self.processing["object_pointcloud"].update(features.object_processing(self.hoi.template, self.hoi.tracking_config))
        check_processing(self)
        if self.hoi:
            self.hoi.check_resources()
        self.camera_parameters: dict[str, np.ndarray] = {}
        self.scene_worker: ThreadPoolExecutor | None = None
        self.scene_task: Future | None = None
        self.scene_key: tuple[int, int] | None = None
        hand = ["timestamp_ns", "qpos", *tactile_columns(self.spec.tactile_fields.values())]
        clocks = CAMERA_TIMESTAMPS if self.spec.cloud_field else ("rgb_timestamp_ns", )
        columns = {"arm": None, "hand": hand, "camera": clocks}
        self.history_fields = {name: columns[name] for name in self.spec.streams}

    def configure_camera(self, camera: CameraSnapshot) -> None:
        if self.spec.needs_images:
            self.features.configure_camera(camera, self.table_plane)
        if self.spec.scene:
            self.scene_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene")
        self._rgb: dict[int, np.ndarray] = {}
        self.camera_parameters = camera_features(self.spec.fields, camera)

    def close(self):
        if self.scene_worker is not None:
            self.scene_worker.shutdown(wait=False)
            if self.scene_task is not None:
                self.scene_task.result(timeout=MODEL_SHUTDOWN_TIMEOUT_S)

    def _scene(self, camera, key, deadline_ns, service):  # 单个任务兼作最近一帧缓存。超时或控制权改变后，迟到结果只回收不复用。
        reject_if(time.monotonic_ns() >= deadline_ns, "scene_timeout", ObservationUnavailable)
        if key != self.scene_key:
            if self.scene_task is not None:
                require(self.scene_task.done(), "scene_busy", ObservationUnavailable)
                self.scene_task.result()
            assert self.scene_worker is not None
            frame = camera.read_sequence(key[1], fields=("rgb", "depth"))
            self.scene_task, self.scene_key = self.scene_worker.submit(self.features.image, frame), key
        task = self.scene_task
        assert task is not None
        if (status := wait_for_task(task, service, deadline_ns)) != "done":
            self.scene_key = None
            raise ObservationUnavailable(f"scene_{status}")
        return require_value(task.result(), "pointcloud_invalid", ObservationUnavailable)

    def get_observation(self, hoi, robot, streams, *, tick, payload, service, deadline_ns=None):
        """给模型的是已对齐样本。IK、限速和健康检查仍使用最新实测。"""
        state, history = read_control_state(robot, tick), {}
        for name, fields in self.history_fields.items():
            end = int(tick[name + "_sequence"])
            history[name] = streams[name].read_range(max(1, end + 1 - HISTORY_SAMPLES), end + 1, fields=fields)
        cloud = hoi.read_cloud(int(tick["cloud_sequence"]), payload=payload) if hoi else None
        aligned = missing = None
        try:
            aligned = align_observation(tick, history, self.spec, self.runtime,
                                        hoi_sequence=cloud["sequence_id"] if cloud else None)
            for name in ("reference_ns", "source_ns", "image_sequence"):
                tick[name] = getattr(aligned, name)
            if self.spec.scene:
                key = int(tick["generation"]), aligned.image_sequence
                expires = aligned.expires_ns if deadline_ns is None else min(deadline_ns, aligned.expires_ns)
                aligned.values.update(self._scene(streams["camera"], key, expires, service))
            elif payload and self.spec.rgb:
                aligned.values.update(streams["camera"].read_sequence(aligned.image_sequence, fields=("rgb", )))
            if payload and cloud is not None:
                aligned.values["object_pointcloud"] = cloud["object_pointcloud"]
        except ObservationUnavailable as exc:
            missing = str(exc)
        return Observation(state.arm, state.hand, int(tick["control_ns"]), aligned=aligned, missing=missing)

    def stack_history(self, rows) -> dict[str, np.ndarray]:
        # 先对不同控制拍做 FK 和图像矫正，再统一在时间维度左侧补首帧。
        spec, samples = self.spec, [row.aligned.values for row in rows]
        arrays = self.features.measured({k: np.stack([s[k] for s in samples]) for k in spec.joint_inputs})
        if spec.rgb and not spec.scene:
            sequences = [row.aligned.image_sequence for row in rows]
            cache, frames = self._rgb, dict(zip(sequences, samples, strict=True))
            self._rgb = {k: cache[k] if k in cache else self.features.image(v)["rgb"] for k, v in frames.items()}
            arrays["rgb"] = np.stack([self._rgb[k] for k in sequences])
        for key in set(spec.fields) - arrays.keys() - self.camera_parameters.keys():
            arrays[key] = np.stack([s[key] for s in samples])
        arrays.update({k: v[None].repeat(len(rows), axis=0) for k, v in self.camera_parameters.items()})
        missing = self.info.n_obs_steps - len(rows)
        indices = [0] * missing + list(range(len(rows))) if missing else slice(None)
        return {k: arrays[k][indices] for k in spec.fields}
