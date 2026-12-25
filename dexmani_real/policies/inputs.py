import time
from concurrent.futures import Future, ThreadPoolExecutor
import numpy as np
from dexmani_real.geometry.camera import CameraSnapshot, camera_features
from dexmani_real.observations.alignment import HISTORY_SAMPLES, ObservationUnavailable, align_observation
from dexmani_real.observations.features import ObservationFeatures
from dexmani_real.observations.snapshot import CAMERA_TIMESTAMPS, Observation, read_control_state
from dexmani_real.observations.spec import ObservationSpec
from dexmani_real.policies.inference import MODEL_SHUTDOWN_TIMEOUT_S, wait_for_task
from dexmani_real.robots.xhand.feedback import tactile_columns
from dexmani_real.utils import reject_if, require

class PolicyInputs:
    def __init__(self, info, runtime, *, record_rgbd: bool = False):
        self.info, self.runtime = info, runtime
        fields = info.observation_fields
        self.spec = ObservationSpec(fields)
        self.features = ObservationFeatures(self.spec, runtime)
        self.depth_enabled = record_rgbd or self.spec.cloud_field is not None  # 仅需固定内外参且不录制时，启动后即可关闭相机。
        self.stream_camera = record_rgbd or "camera" in self.spec.streams
        self.needs_camera = self.stream_camera or "camera_intrinsic" in fields or "camera_extrinsic" in fields
        self.needs_extrinsics = self.spec.cloud_field is not None or "camera_extrinsic" in fields
        self.camera_parameters: dict[str, np.ndarray] = {}
        self.scene_worker: ThreadPoolExecutor | None = None
        self.scene_task: Future | None = None
        self.scene_key: tuple[int, int] | None = None
        hand = ["timestamp_ns", *tactile_columns(self.spec.tactile_fields.values())]
        if "hand_qpos" in self.spec.joint_inputs:
            hand.append("qpos")
        clocks = CAMERA_TIMESTAMPS if self.depth_enabled else CAMERA_TIMESTAMPS[:2]
        columns = {"arm": None, "hand": hand, "camera": clocks}
        self.history_fields = {name: columns[name] for name in self.spec.streams}

    def configure_camera(self, camera: CameraSnapshot, table_plane) -> None:
        if self.spec.needs_images:
            self.features.configure_camera(camera, table_plane)
        if self.spec.scene:
            self.scene_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene")
        self._rgb: dict[int, np.ndarray] = {}
        fields = self.spec.fields
        # Session 已按模型需求加载外参，固定相机参数无需逐帧入队。
        self.camera_parameters = camera_features(
            intrinsic=camera.color.matrix() if "camera_intrinsic" in fields else None,
            base_from_color=camera.T_xarm_base_from_color if "camera_extrinsic" in fields else None)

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
        status = wait_for_task(task, service, deadline_ns)
        if status != "done":
            self.scene_key = None
            raise ObservationUnavailable(f"scene_{status}")
        image = task.result()
        require(image is not None, "pointcloud_invalid", ObservationUnavailable)
        return image

    def get_observation(self, channels, robot, streams, *, tick, payload, service, deadline_ns=None):
        """给模型的是已对齐样本。IK、限速和健康检查仍使用最新实测。"""
        state = read_control_state(robot, tick)
        history = {}
        for name, fields in self.history_fields.items():
            end = int(tick[name + "_sequence"])
            history[name] = streams[name].read_range(max(1, end + 1 - HISTORY_SAMPLES), end + 1, fields=fields)
        cloud = channels.read_cloud(int(tick["cloud_sequence"]), payload=payload) if self.spec.hoi else None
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
        joints = {k: np.stack([row.aligned.values[k] for row in rows]) for k in self.spec.joint_inputs}
        arrays = self.features.measured(joints)
        if missing := self.info.n_obs_steps - len(rows):
            indices = [0] * missing + list(range(len(rows)))  # FK 结果和其余传感器共用同一组控制行下标。
            arrays = {name: value[indices] for name, value in arrays.items()}
            rows = [rows[i] for i in indices]
        if self.spec.rgb and not self.spec.scene:
            frames = {row.aligned.image_sequence: row.aligned.values for row in rows}  # 仅矫正窗口内 RGB，重复和补帧共用结果。
            self._rgb = {
                seq: self._rgb[seq] if seq in self._rgb else self.features.image(frame)["rgb"] for seq, frame in frames.items()
            }
            arrays["rgb"] = np.stack([self._rgb[row.aligned.image_sequence] for row in rows])
        for name, vector in self.camera_parameters.items():
            arrays[name] = vector[None].repeat(len(rows), axis=0)
        return {
            name: arrays[name] if name in arrays else np.stack([row.aligned.values[name] for row in rows])
            for name in self.spec.fields
        }
