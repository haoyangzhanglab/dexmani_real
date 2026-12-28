import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import numpy as np
from dexmani_real.actions import ACTION_BY_MODE, ACTION_DIMS, action_metadata
from dexmani_real.configs.real import XYZRGB_DIM
from dexmani_real.geometry.camera import CameraSnapshot, camera_features
from dexmani_real.object_tracking.task import HOITrackingTask
from dexmani_real.observations import features
from dexmani_real.observations.alignment import AlignedObservation, ObservationUnavailable, align_observation
from dexmani_real.observations.snapshot import CAMERA_TIMESTAMPS, Observation, read_control_state
from dexmani_real.policies.action_chunking import policy_control_hz
from dexmani_real.policies.inference import MODEL_SHUTDOWN_TIMEOUT_S, wait_for_task
from dexmani_real.robots.commands import COMMAND_LEASE_NS
from dexmani_real.robots.xhand.feedback import tactile_columns
from dexmani_real.utils import logger, reject_if, require, require_value

def check_policy_layout(policy, runtime) -> None:
    info = policy.info
    key = policy.action_key
    require(
        key in ACTION_DIMS and ACTION_BY_MODE.get(info.action_mode) == key,
        f"invalid action mode {info.action_mode}",
    )
    require(info.control_action_dim == ACTION_DIMS[key], f"{key}: invalid action dimension")
    training = info.data_processing
    require(isinstance(training, dict) and training.get(key) == action_metadata(key), f"{key} 动作定义或提交条件不符")

    shapes = policy.observation_shapes
    require(
        shapes.keys() <= features.POLICY_OBSERVATIONS,
        f"unsupported modalities: {shapes.keys() - features.POLICY_OBSERVATIONS}",
    )
    fixed = features.FIXED_OBSERVATION_SHAPES | {"hand_pointcloud": (runtime.hand_num_points, 3)}
    for name in fixed.keys() & shapes.keys():
        require(shapes[name] == fixed[name], f"{name}: checkpoint {shapes[name]}, Real {fixed[name]}")

    if "point_cloud" in shapes:
        shape = shapes["point_cloud"]
        reject_if(len(shape) != 2 or shape[-1] not in (3, XYZRGB_DIM), "expected point cloud [N,3] or [N,6]")
        policy.check_point_count(runtime.pointcloud.num_points)

    if (rgb_hw := policy.calibrated_rgb_hw) is not None and rgb_hw != runtime.camera.image_shape:
        raise ValueError(f"Calibrated RGB requires camera (height, width)={rgb_hw}, got {runtime.camera.image_shape}")

def check_deployment(policy, runtime) -> float:
    """按检查点的训练周期核对设备和调度约束，返回部署频率。"""
    require(runtime.hand.enabled, "Dexterous policy deployment requires hand.enabled=true")
    check_policy_layout(policy, runtime)

    info, execution = policy.info, runtime.execution
    mode, prefetch_steps = execution.mode, execution.prefetch_steps
    require(mode != "rtc" or info.supports_rtc, "Policy does not support RTC", NotImplementedError)
    if prefetch_steps is not None:
        require(
            prefetch_steps <= info.n_action_steps and prefetch_steps + 2 <= info.future_steps,
            f"{mode} prefetch_steps={prefetch_steps} 不能超过动作步数 {info.n_action_steps}，"
            f"且需在预测长度 {info.future_steps} 内预留一步动作和一拍交接",
        )

    hz = policy_control_hz(info)
    budget_ns, period_ns = runtime.hand.submission_budget_ns, runtime.control_period_ns(hz)
    max_age_ns = round(execution.max_prediction_age_s * 1e9)
    require(period_ns < COMMAND_LEASE_NS, "control_dt_s must fit the arm command lease")
    first_step_ns = budget_ns + (0 if mode == "sync" else period_ns)
    require(
        max_age_ns > first_step_ns,
        f"max_prediction_age_s must cover first handoff and hand submission (> {first_step_ns / 1e9:g}s)",
    )
    if prefetch_steps and max_age_ns <= prefetch_steps * period_ns + budget_ns:
        logger.warning("按预取上限等待将耗尽首步提交预算，请核对 prefetch_steps。")
    return hz

def check_processing(inputs):
    for name, actual in inputs.processing.items():
        expected = inputs.info.data_processing.get(name)
        require(isinstance(expected, dict), f"{name}: 缺少训练预处理参数")
        if name in inputs.spec.tactile_fields:  # 校准状态在连接后单独核对。
            expected = {k: v for k, v in expected.items() if k not in ("calibrated", "bias_applied", "mixed")}
        require(actual == expected, f"{name}: 训练与实际预处理不一致")

class PolicyInputs:
    def __init__(self, info, runtime, *, task_dir: str | Path | None = None):
        self.info = info
        self.spec = features.ObservationSpec(info.observation_fields, runtime)
        self.features = features.ObservationFeatures(self.spec)
        self.table_plane = runtime.load_pointcloud_plane() if self.spec.scene else None
        self.processing = self.features.processing_metadata(self.table_plane, rgb_shape=runtime.camera.image_shape)

        self.hoi = None
        if self.spec.hoi:
            if task_dir is None:
                raise ValueError("HOI policy requires --task-dir")
            self.hoi = HOITrackingTask(task_dir, runtime)
            self.processing["object_pointcloud"].update(features.object_processing(self.hoi))
        check_processing(self)
        if self.hoi:
            self.hoi.check_resources()

        self.camera_parameters: dict[str, np.ndarray] = {}
        self.scene_worker: ThreadPoolExecutor | None = None
        self.scene_task: Future | None = None
        self.scene_key: tuple[int, int] | None = None

        hand_fields = ["timestamp_ns", "qpos", *tactile_columns(self.spec.tactile_fields.values())]
        clock = self.spec.camera_clock
        camera_fields = CAMERA_TIMESTAMPS if clock == "timestamp_ns" else (clock, )
        self.history_fields = {"arm": None, "hand": hand_fields, "camera": camera_fields}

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

    def _scene(self, camera, key, deadline_ns, service):
        reject_if(time.monotonic_ns() >= deadline_ns, "scene_timeout", ObservationUnavailable)

        # 同一控制权下的同一帧可复用计算结果，迟到的旧任务只回收。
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

        def read_range(name, start, stop):
            return streams[name].read_range(start, stop, fields=self.history_fields[name])

        control = read_control_state(robot, tick)
        cloud = hoi.read_cloud(int(tick["cloud_sequence"]), payload=payload) if hoi else None
        aligned = missing = None
        try:
            aligned = align_observation(tick, self.spec, read_range, hoi_sequence=cloud["sequence_id"] if cloud else None)
            for name in ("reference_ns", "source_ns", "image_sequence"):
                tick[name] = getattr(aligned, name)

            if self.spec.scene:
                scene_key = int(tick["generation"]), aligned.image_sequence
                scene_by_ns = aligned.expires_ns if deadline_ns is None else min(deadline_ns, aligned.expires_ns)
                aligned.values.update(self._scene(streams["camera"], scene_key, scene_by_ns, service))
            elif payload and self.spec.rgb:
                aligned.values.update(streams["camera"].read_sequence(aligned.image_sequence, fields=("rgb", )))

            if payload and cloud is not None:
                aligned.values["object_pointcloud"] = cloud["object_pointcloud"]
        except ObservationUnavailable as exc:
            missing = str(exc)

        return Observation(control.arm, control.hand, int(tick["control_ns"]), aligned=aligned, missing=missing)

    def stack_history(self, rows: tuple[AlignedObservation, ...]) -> dict[str, np.ndarray]:
        spec, samples = self.spec, [row.values for row in rows]
        arrays = self.features.measured({
            key: np.stack([sample[key] for sample in samples])
            for key in spec.joint_inputs
        })

        if spec.rgb and not spec.scene:
            # 多个控制拍可能对齐到同一帧，只校正一次。
            sequences = [row.image_sequence for row in rows]
            cached_rgb, frames = self._rgb, dict(zip(sequences, samples, strict=True))
            self._rgb = {
                seq: cached_rgb[seq] if seq in cached_rgb else self.features.image(frame)["rgb"]
                for seq, frame in frames.items()
            }
            arrays["rgb"] = np.stack([self._rgb[seq] for seq in sequences])

        for key in set(spec.fields) - arrays.keys() - self.camera_parameters.keys():
            arrays[key] = np.stack([sample[key] for sample in samples])
        arrays.update({key: value[None].repeat(len(rows), axis=0) for key, value in self.camera_parameters.items()})

        # 最后统一左填充，避免为重复的首帧重算 FK 和图像特征。
        pad_steps = self.info.n_obs_steps - len(rows)
        indices = [0] * pad_steps + list(range(len(rows))) if pad_steps else slice(None)
        return {key: arrays[key][indices] for key in spec.fields}
