"""采样策略与录制所需的观测，按检查点的字段和历史长度构造模型输入。"""

import time
from typing import Literal, NamedTuple

import numpy as np

from dexmani_real.devices.hand.feedback import TACTILE_CHANNELS, tactile_validity
from dexmani_real.geometry.camera import CameraSnapshot, camera_features, init_undistort_maps, pinhole_rgb
from dexmani_real.perception.features import OBSERVATION_FIELDS, RobotFeatures
from dexmani_real.runtime.observation import RAW_CAMERA_FIELDS, Observation, camera_issue, source_issue
from dexmani_real.runtime.streams import SensorChannels


class PolicySample(NamedTuple):
    """只为实际录制保留 Raw。预热、等待和自主控制也检查录制相机的来源时间。"""

    model: Observation
    raw: Observation | None = None
    recording_issue: str | None = None


class PolicyInputs:
    def __init__(self, info, runtime, *, record_raw: bool = False):
        self.info, self.runtime = info, runtime
        fields = info.observation_fields
        unknown = set(fields) - OBSERVATION_FIELDS
        if unknown:
            raise ValueError(f"Real has no live producer for requested modalities: {sorted(unknown)}")
        self.features = RobotFeatures(fields, runtime.hand_num_points)
        self.record_raw = record_raw
        self.rgb = "rgb" in fields
        self.cloud_field = next((name for name in ("object_pointcloud", "point_cloud") if name in fields), None)
        self.hoi = self.cloud_field == "object_pointcloud"
        self.scene_cloud = runtime.pointcloud if self.cloud_field == "point_cloud" else None
        self.tactile_channels = TACTILE_CHANNELS if record_raw else tuple(self.features.tactile_fields.values())
        # 仅需固定内外参且不录制时，启动后即可关闭相机。
        self.depth_enabled = record_raw or self.cloud_field is not None
        self.stream_camera = self.depth_enabled or self.rgb
        needs_camera = self.stream_camera or "camera_intrinsic" in fields or "camera_extrinsic" in fields
        self.camera_config = runtime.camera if needs_camera else None
        if self.camera_config is not None:
            self.camera_config.validate()
        self.extrinsics: Literal["required", "optional"] | None = "optional" if record_raw else None
        if self.cloud_field or "camera_extrinsic" in fields:
            self.extrinsics = "required"
        self.camera_parameters: dict[str, np.ndarray] = {}

    def make_channels(self, *, vr: bool) -> SensorChannels:
        """设备启动时再分配共享内存。录制增加的载荷不改变模型输入。"""
        return SensorChannels(
            camera=self.camera_config,
            vr=vr,
            hoi=self.hoi,
            depth_enabled=self.depth_enabled,
            pointcloud_num_points=self.scene_cloud.num_points if self.scene_cloud is not None else None,
            include_derived_rgb=self.scene_cloud is not None and self.rgb,
        )

    def configure_camera(self, camera: CameraSnapshot) -> None:
        fields = self.info.observation_fields
        self.rgb_maps = init_undistort_maps(camera.color) if self.rgb else None
        self._rgb_cache: dict[int, np.ndarray] = {}
        # Session 已按模型需求加载外参，固定相机参数无需逐帧入队。
        self.camera_parameters = camera_features(
            intrinsic=camera.color.matrix() if "camera_intrinsic" in fields else None,
            base_from_color=camera.T_xarm_base_from_color if "camera_extrinsic" in fields else None,
        )

    def read(self, channels, robot, payload: Literal["metadata", "model", "record"]) -> PolicySample:
        """共享一次关节采样。模型历史不持有深度，写盘队列不持有点云。"""
        control_ns = time.monotonic_ns()
        state = robot.read_state()
        record = self.record_raw and payload == "record"
        visual = payload != "metadata"
        rgb = cloud = None
        if self.scene_cloud is not None:
            cloud, rgb = channels.read_scene(include_payloads=visual)
        elif self.hoi:
            cloud = channels.read_hoi(include_points=visual)

        # 场景 RGB 随点云就绪。直接使用相机 RGB 时，模型和录制共用一次读取。
        direct_rgb = self.rgb and self.scene_cloud is None
        if direct_rgb:
            fields = ("rgb",) if visual else ()
            rgb = camera = channels.read_camera(fields=RAW_CAMERA_FIELDS if record else fields)
            if record and camera is not None:
                rgb = camera.copy()
                del rgb["depth"]
        stamp = time.monotonic_ns()
        model = Observation.from_state(state, control_ns, stamp, camera=rgb, cloud=cloud)
        if not self.record_raw:
            return PolicySample(model)
        if not direct_rgb:
            camera = channels.read_camera(fields=RAW_CAMERA_FIELDS if record else ())
            stamp = time.monotonic_ns()
        issue = camera_issue(camera, self.runtime.camera, now_ns=stamp)
        raw = Observation.from_state(state, control_ns, stamp, camera=camera) if record and not issue else None
        return PolicySample(model, raw, issue)

    def tracking_unavailable(self, channels) -> bool:
        """控制拍之间只读取当前请求的跟踪元数据，读取完成后核对来源时效。"""
        if not self.hoi:
            return False
        packet = channels.read_hoi()
        return source_issue("hoi", packet, self.runtime.execution.hoi_max_age_s, time.monotonic_ns()) is not None

    def issue(self, row: Observation, *, now_ns: int | None = None) -> str | None:
        """整帧按同一时刻检查。必需来源优先于可恢复的物体跟踪中断。"""
        now = time.monotonic_ns() if now_ns is None else now_ns
        runtime = self.runtime
        if issue := row.feedback_issue(runtime.arm, runtime.hand, now_ns=now):
            return issue
        for channel in self.features.tactile_fields.values():
            valid = tactile_validity(row.hand, channel, max_age_s=runtime.hand.tactile_max_age_s, now_ns=now)
            if not valid.all():
                return f"hand_tactile_{channel}_unavailable_or_stale: fingers={np.flatnonzero(~valid).tolist()}"
        if self.scene_cloud is not None:
            if row.cloud is not None and not row.cloud["valid"]:
                return "pointcloud_invalid"
            return source_issue("pointcloud", row.cloud, runtime.camera.max_frame_age_s, now)
        if self.rgb and (issue := camera_issue(row.camera, runtime.camera, now_ns=now)):
            return issue
        if self.hoi:
            return source_issue("hoi", row.cloud, runtime.execution.hoi_max_age_s, now)
        return None

    def stack_history(self, rows) -> dict[str, np.ndarray]:
        """模型线程按需组帧。首次预测与断段恢复时用首帧补齐，只对真实样本计算 FK。"""
        joints = {}
        if "arm_qpos" in self.features.joint_inputs:
            joints["arm_qpos"] = np.concatenate([row.arm["qpos"] for row in rows])
        if "hand_qpos" in self.features.joint_inputs:
            joints["hand_qpos"] = np.concatenate([row.hand["qpos"] for row in rows])
        arrays = self.features.measured(joints)
        if missing := self.info.n_obs_steps - len(rows):
            # FK 结果和其余传感器共用同一组控制行下标。
            indices = [0] * missing + list(range(len(rows)))
            arrays = {name: value[indices] for name, value in arrays.items()}
            rows = [rows[i] for i in indices]
        for name, channel in self.features.tactile_fields.items():
            arrays[name] = np.concatenate([row.hand[f"tactile_{channel}"] for row in rows])
        if field := self.cloud_field:
            arrays[field] = np.array([row.cloud[field] for row in rows])
        if self.rgb:
            arrays["rgb"] = self._rgb_history(rows)
        # torch.from_numpy 与输入共享内存，模型原地预处理不能改写下一窗的标定。
        for name, vector in self.camera_parameters.items():
            arrays[name] = vector[None].repeat(len(rows), axis=0)
        return {name: arrays[name] for name in self.info.observation_fields}

    def _rgb_history(self, rows) -> np.ndarray:
        """只保留当前窗口。重叠历史、相机重复帧和首帧填充共用一次矫正。"""
        if self.rgb_maps is None:
            return np.array([row.camera["rgb"] for row in rows])
        frames = {}
        for row in rows:
            sequence = row.camera["sequence_id"]
            if sequence not in frames:
                rgb = self._rgb_cache.get(sequence)
                frames[sequence] = rgb if rgb is not None else pinhole_rgb(row.camera["rgb"], self.rgb_maps)
        self._rgb_cache = frames
        return np.array([frames[row.camera["sequence_id"]] for row in rows])
