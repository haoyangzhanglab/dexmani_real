"""采样策略与录制所需的观测，按检查点的字段和历史长度构造模型输入。"""

import time
from concurrent.futures import Future, ThreadPoolExecutor, wait

import numpy as np

from dexmani_real.deploy.model_interface import MODEL_SHUTDOWN_TIMEOUT_S
from dexmani_real.geometry.camera import CameraSnapshot, camera_features
from dexmani_real.perception.alignment import HISTORY_SAMPLES, Unavailable, align
from dexmani_real.perception.features import OBSERVATION_FIELDS, RobotFeatures
from dexmani_real.runtime.observation import Observation, read_control_state, source_issue
from dexmani_real.runtime.streams import SensorChannels, capture_tick


class PolicyInputs:
    def __init__(self, info, runtime, *, record_rgbd: bool = False):
        self.info, self.runtime = info, runtime
        fields = info.observation_fields
        unknown = set(fields) - OBSERVATION_FIELDS
        if unknown:
            raise ValueError(f"Real has no live producer for requested modalities: {sorted(unknown)}")
        self.features = RobotFeatures(fields, runtime.hand_num_points)
        self.rgb = "rgb" in fields
        self.cloud_field = next((name for name in ("object_pointcloud", "point_cloud") if name in fields), None)
        self.hoi = self.cloud_field == "object_pointcloud"
        self.scene = self.cloud_field == "point_cloud"
        # 仅需固定内外参且不录制时，启动后即可关闭相机。
        self.depth_enabled = record_rgbd or self.cloud_field is not None
        self.stream_camera = self.depth_enabled or self.rgb
        needs_camera = self.stream_camera or "camera_intrinsic" in fields or "camera_extrinsic" in fields
        self.camera_config = runtime.camera if needs_camera else None
        if self.camera_config is not None:
            self.camera_config.validate()
        self.needs_extrinsics = self.cloud_field is not None or "camera_extrinsic" in fields
        self.camera_parameters: dict[str, np.ndarray] = {}
        self.scene_worker: ThreadPoolExecutor | None = None
        self.scene_task: Future | None = None
        self.scene_key: tuple[int, int] | None = None
        self.hand_fields = ["timestamp_ns"]
        if "hand_qpos" in self.features.joint_inputs:
            self.hand_fields.append("qpos")
        for channel in self.features.tactile_fields.values():
            self.hand_fields.extend([f"tactile_{channel}", f"tactile_{channel}_timestamp_ns"])

    def make_channels(self, *, vr: bool) -> SensorChannels:
        """设备启动时再分配共享内存。录制增加的载荷不改变模型输入。"""
        return SensorChannels(camera=self.camera_config, vr=vr, hoi=self.hoi, depth_enabled=self.depth_enabled)

    def configure_camera(self, camera: CameraSnapshot, table_plane=None) -> None:
        if self.scene or self.rgb:
            self.features.configure_camera(camera, self.runtime.pointcloud, table_plane)
        if self.scene:
            self.scene_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene")
        self._rgb: dict[int, np.ndarray] = {}
        fields = self.info.observation_fields
        # Session 已按模型需求加载外参，固定相机参数无需逐帧入队。
        self.camera_parameters = camera_features(
            intrinsic=camera.color.matrix() if "camera_intrinsic" in fields else None,
            base_from_color=camera.T_xarm_base_from_color if "camera_extrinsic" in fields else None,
        )

    def close(self):
        if self.scene_worker is not None:
            self.scene_worker.shutdown(wait=False)
            if self.scene_task is not None:
                self.scene_task.result(timeout=MODEL_SHUTDOWN_TIMEOUT_S)

    def _scene(self, camera, key, deadline_ns, service):
        """单个任务兼作最近一帧缓存。超时或控制权改变后，迟到结果只回收不复用。"""
        if time.monotonic_ns() >= deadline_ns:
            raise Unavailable("scene_timeout")
        if key != self.scene_key:
            if self.scene_task is not None:
                if not self.scene_task.done():
                    raise Unavailable("scene_busy")
                self.scene_task.result()
            assert self.scene_worker is not None
            frame = camera.read_sequence(key[1], fields=("rgb", "depth"))
            self.scene_task = self.scene_worker.submit(self.features.image, frame)
            self.scene_key = key

        task = self.scene_task
        assert task is not None
        while True:
            done = task.done()
            if service is not None and service() is False:
                self.scene_key = None
                raise Unavailable("scene_interrupted")
            remaining = deadline_ns - time.monotonic_ns()
            if remaining <= 0:
                self.scene_key = None
                raise Unavailable("scene_timeout")
            if done:
                image = task.result()
                if image is None:
                    raise Unavailable("pointcloud_invalid")
                return image
            wait((task,), timeout=min(0.005, remaining / 1e9))

    def read(self, channels, robot, streams, *, tick=None, payload=True, deadline_ns=None, service=None):
        """给模型的是已对齐样本。IK、限速和健康检查仍使用最新实测。"""
        if tick is None:
            tick = capture_tick(streams)
        state = read_control_state(robot, tick)
        history = {}
        for name in self.features.streams:
            end = int(tick[name + "_sequence"])
            fields = channels.camera_clocks if name == "camera" else None
            if name == "hand":
                fields = self.hand_fields
            history[name] = streams[name].read_range(max(1, end + 1 - HISTORY_SAMPLES), end + 1, fields=fields)
        cloud = channels.read_cloud(int(tick["cloud_sequence"]), payload=payload) if self.hoi else None
        camera = aligned = missing = None
        try:
            aligned = align(
                tick, history, self.features, self.runtime, hoi_sequence=cloud["sequence_id"] if cloud else None
            )
            tick["reference_ns"], tick["source_ns"], tick["image_sequence"] = (
                aligned.reference_ns,
                aligned.source_ns,
                aligned.image_sequence,
            )
            if payload and self.scene:
                key = int(tick["generation"]), aligned.image_sequence
                expires = aligned.expires_ns if deadline_ns is None else min(deadline_ns, aligned.expires_ns)
                camera = self._scene(streams["camera"], key, expires, service)
            elif payload and self.rgb:
                camera = streams["camera"].read_sequence(aligned.image_sequence, fields=("rgb",))
        except Unavailable as exc:
            missing = str(exc)
        return Observation(
            state.arm, state.hand, int(tick["control_ns"]), camera=camera, cloud=cloud, aligned=aligned, missing=missing
        )

    def tracking_unavailable(self, channels) -> bool:
        """控制拍之间只读取当前请求的跟踪元数据，读取完成后核对来源时效。"""
        if not self.hoi:
            return False
        packet = channels.read_cloud()
        return source_issue("hoi", packet, self.runtime.execution.hoi_max_age_s, time.monotonic_ns()) is not None

    def issue(self, row, *, now_ns=None):
        now = time.monotonic_ns() if now_ns is None else now_ns
        if row.missing:
            return row.missing
        if now >= row.aligned.expires_ns:
            return row.aligned.expiry_reason
        return None

    def stack_history(self, rows) -> dict[str, np.ndarray]:
        """模型线程按需组帧。首次预测与断段恢复时用首帧补齐，只对真实样本计算 FK。"""
        joints = {k: np.stack([row.aligned.values[k] for row in rows]) for k in self.features.joint_inputs}
        arrays = self.features.measured(joints)
        if missing := self.info.n_obs_steps - len(rows):
            # FK 结果和其余传感器共用同一组控制行下标。
            indices = [0] * missing + list(range(len(rows)))
            arrays = {name: value[indices] for name, value in arrays.items()}
            rows = [rows[i] for i in indices]
        for name in self.features.tactile_fields:
            arrays[name] = np.stack([row.aligned.values[name] for row in rows])
        if self.hoi:
            arrays["object_pointcloud"] = np.stack([row.cloud["object_pointcloud"] for row in rows])
        if self.scene:
            for key in rows[0].camera:
                arrays[key] = np.stack([row.camera[key] for row in rows])
        elif self.rgb:
            # 只矫正当前模型窗口用到的 RGB。重复帧和段首补帧共用结果。
            frames = {row.aligned.image_sequence: row.camera for row in rows}
            self._rgb = {
                seq: self._rgb[seq] if seq in self._rgb else self.features.image(frame)["rgb"]
                for seq, frame in frames.items()
            }
            arrays["rgb"] = np.stack([self._rgb[row.aligned.image_sequence] for row in rows])
        for name, vector in self.camera_parameters.items():
            arrays[name] = vector[None].repeat(len(rows), axis=0)
        return {name: arrays[name] for name in self.info.observation_fields}
