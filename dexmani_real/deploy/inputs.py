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
        self.rgb_fields: tuple[str, ...] = ("rgb",) if "rgb" in fields else ()
        self.cloud_field = next((name for name in ("object_pointcloud", "point_cloud") if name in fields), None)
        self.hoi = self.cloud_field == "object_pointcloud"
        self.scene_cloud = runtime.pointcloud if self.cloud_field == "point_cloud" else None
        self.tactile_channels = TACTILE_CHANNELS if record_raw else tuple(self.features.tactile_fields.values())
        # 仅需固定内外参且不录制时，启动后即可关闭相机。
        self.depth_enabled = record_raw or self.cloud_field is not None
        self.stream_camera = self.depth_enabled or bool(self.rgb_fields)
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
        # DAgger 仅录人工接管，用接管拍的实时相机。自主录制才随点云传递整帧 RGB-D。
        paired_fields = RAW_CAMERA_FIELDS if self.record_raw and not vr else self.rgb_fields
        return SensorChannels(
            camera=self.camera_config,
            vr=vr,
            hoi=self.hoi,
            depth_enabled=self.depth_enabled,
            pointcloud_num_points=self.scene_cloud.num_points if self.scene_cloud is not None else None,
            derived_camera_fields=paired_fields if self.cloud_field else (),
        )

    def configure_camera(self, camera: CameraSnapshot) -> None:
        fields = self.info.observation_fields
        self.rgb_maps = init_undistort_maps(camera.color) if self.rgb_fields else None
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
        fields = self.rgb_fields if visual else ()
        if record:
            fields = RAW_CAMERA_FIELDS
        camera = rgb = cloud = None
        if self.cloud_field:
            cloud = channels.read_cloud(fields=(self.cloud_field, *fields) if visual else ())
            if cloud is not None and (self.rgb_fields or record):
                # 只拆分引用。模型的 RGB 和录制的 RGB-D 都取生成点云的那一帧。
                camera = {key: cloud[key] for key in channels.camera_clocks}
                camera["sequence_id"] = int(cloud["source_camera_sequence"])
                for name in fields:
                    camera[name] = cloud.pop(name)
        elif self.stream_camera:
            camera = channels.read_camera(fields=fields)

        # 准入、等待和人工接管前只检查实时相机。
        required = camera
        if self.record_raw and self.cloud_field and (not record or cloud is None):
            required = channels.read_camera(fields=())
        stamp = time.monotonic_ns()
        issue = camera_issue(required, self.runtime.camera, now_ns=stamp) if self.record_raw else None
        # 跟踪器会沿用最后一份完整结果。配套图像过期时等待新结果，另查相机是否停流。
        if record and self.hoi and cloud is not None and issue:
            camera = cloud = None
            required = channels.read_camera(fields=())
            stamp = time.monotonic_ns()
            issue = camera_issue(required, self.runtime.camera, now_ns=stamp)
        if self.rgb_fields and camera is not None:
            rgb = {"timestamp_ns": int(camera["rgb_timestamp_ns"]), "sequence_id": camera["sequence_id"]}
            if visual:
                rgb["rgb"] = camera["rgb"]
        model = Observation.from_state(state, control_ns, stamp, camera=rgb, cloud=cloud)
        if issue and required is not None:
            rgb_ns, depth_ns = int(required["rgb_timestamp_ns"]), int(required["depth_timestamp_ns"])
            if rgb_ns != depth_ns:
                issue = "recording_depth_stale" if depth_ns < rgb_ns else "recording_rgb_stale"
        raw = (
            Observation.from_state(state, control_ns, stamp, camera=camera)
            if record and camera is not None and not issue
            else None
        )
        return PolicySample(model, raw, issue)

    def tracking_unavailable(self, channels) -> bool:
        """控制拍之间只读取当前请求的跟踪元数据，读取完成后核对来源时效。"""
        if not self.hoi:
            return False
        packet = channels.read_cloud()
        return source_issue("hoi", packet, self.runtime.execution.hoi_max_age_s, time.monotonic_ns()) is not None

    def source_times(self, row: Observation) -> dict[str, int]:
        """最新一行实际参与模型的动态来源。FK 沿用实测关节时间，录制附加字段不参与。"""
        stamps = {}
        if "arm_qpos" in self.features.joint_inputs:
            stamps["arm"] = int(row.arm["timestamp_ns"][0])
        if "hand_qpos" in self.features.joint_inputs:
            assert row.hand is not None
            stamps["hand"] = int(row.hand["timestamp_ns"][0])
        for channel in self.features.tactile_fields.values():
            assert row.hand is not None
            stamps[channel] = int(row.hand[f"tactile_{channel}_timestamp_ns"].min())
        if self.rgb_fields:
            assert row.camera is not None
            stamps["rgb"] = int(row.camera["timestamp_ns"])
        if self.cloud_field:
            assert row.cloud is not None
            stamps[self.cloud_field] = int(row.cloud["timestamp_ns"])
        return stamps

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
        if self.hoi and (issue := source_issue("hoi", row.cloud, runtime.execution.hoi_max_age_s, now)):
            return issue
        if self.rgb_fields and (issue := camera_issue(row.camera, runtime.camera, now_ns=now)):
            return "hoi_stale" if self.hoi else issue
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
        if self.rgb_fields:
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
