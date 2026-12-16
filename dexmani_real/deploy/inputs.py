"""采样策略与录制所需的观测，按检查点的字段和历史长度构造模型输入。"""

import time
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from dexmani_real.devices.hand.feedback import TACTILE_CHANNELS
from dexmani_real.geometry.camera import CameraSnapshot, camera_features, init_undistort_maps, pinhole_rgb
from dexmani_real.perception.features import OBSERVATION_FIELDS, RobotFeatures
from dexmani_real.runtime.observation import (
    RAW_CAMERA_FIELDS,
    Observation,
    ObservationNeeds,
    camera_issue,
    read_observation,
)
from dexmani_real.runtime.streams import SensorChannels


@dataclass(frozen=True, slots=True)
class PolicySample:
    """只为实际录制保留 Raw。预热、等待和自主控制也检查录制相机的来源时间。"""

    model: Observation
    raw: Observation | None = None
    recording_issue: str | None = None


class PolicyInputs:
    def __init__(self, info, runtime, *, record_raw: bool = False):
        self.info = info
        fields = info.observation_fields
        unknown = set(fields) - OBSERVATION_FIELDS
        if unknown:
            raise ValueError(f"Real has no live producer for requested modalities: {sorted(unknown)}")
        self.features = RobotFeatures(fields, runtime.hand_num_points)
        self.needs = ObservationNeeds(
            # 部署预检已排除两种点云混用。
            cloud_field=next((name for name in ("object_pointcloud", "point_cloud") if name in fields), None),
            camera_fields=("rgb",) if "rgb" in fields else (),
            required_tactile=tuple(self.features.tactile_fields.values()),
        )
        # 场景点云和配套 RGB 共用派生帧，录制的原始 RGB-D 始终从相机另取。
        self.scene_cloud = runtime.pointcloud if self.needs.cloud_field == "point_cloud" else None
        self.record_raw = record_raw
        self.record_needs = self.needs
        if record_raw and self.scene_cloud is None:
            self.record_needs = replace(self.needs, camera_fields=RAW_CAMERA_FIELDS)
        self.tactile_channels = TACTILE_CHANNELS if record_raw else self.needs.required_tactile
        # 仅需固定内外参且不录制时，启动后即可关闭相机。
        self.stream_camera = record_raw or bool(self.needs.camera_fields or self.needs.cloud_field)
        needs_camera = self.stream_camera or "camera_intrinsic" in fields or "camera_extrinsic" in fields
        self.camera_config = runtime.camera if needs_camera else None
        if self.camera_config is not None:
            self.camera_config.validate()
        self.extrinsics: Literal["required", "optional"] | None = "optional" if record_raw else None
        if self.needs.cloud_field or "camera_extrinsic" in fields:
            self.extrinsics = "required"
        self.camera_parameters: dict[str, np.ndarray] = {}

    def make_channels(self, *, vr: bool) -> SensorChannels:
        """设备启动时再分配共享内存。录制增加的载荷不改变模型输入。"""
        return SensorChannels(
            camera=self.camera_config,
            vr=vr,
            hoi=self.needs.hoi,
            depth_enabled=self.record_raw or self.needs.cloud_field is not None,
            pointcloud_num_points=self.scene_cloud.num_points if self.scene_cloud is not None else None,
            include_derived_rgb=self.scene_cloud is not None and "rgb" in self.needs.camera_fields,
        )

    def configure_camera(self, camera: CameraSnapshot) -> None:
        fields = self.info.observation_fields
        self.rgb_maps = init_undistort_maps(camera.color) if "rgb" in fields else None
        self._rgb_cache: dict[int, np.ndarray] = {}
        # Session 已按模型需求加载外参，固定相机参数无需逐帧入队。
        parameters = camera_features(
            intrinsic=camera.color.matrix() if "camera_intrinsic" in fields else None,
            base_from_color=camera.T_xarm_base_from_color if "camera_extrinsic" in fields else None,
        )
        self.camera_parameters = {
            name: np.repeat(value[None], self.info.n_obs_steps, axis=0) for name, value in parameters.items()
        }

    def read(self, channels, robot, payload: Literal["metadata", "model", "record"]) -> PolicySample:
        """共享一次关节采样。模型历史不持有深度，写盘队列不持有点云。"""
        record = payload == "record"
        needs = self.record_needs if record else self.needs
        row = read_observation(channels, robot, needs=needs, include_visual_payloads=payload != "metadata")
        if not self.record_raw:
            return PolicySample(row)
        model = row
        camera, stamp = row.camera, row.observation_timestamp_ns
        if self.scene_cloud is not None or not needs.camera_fields:
            # 派生 RGB 与场景点云同帧。独立读取的录制相机可能已经更新。
            camera = channels.read_camera(fields=RAW_CAMERA_FIELDS if record else ())
            stamp = time.monotonic_ns()
        elif record:
            rgb = camera.copy() if self.needs.camera_fields and camera is not None else None
            if rgb is not None:
                del rgb["depth"]
            model = replace(row, camera=rgb)
        issue = camera_issue(camera, self.camera_config, now_ns=stamp)
        if not record or issue:
            return PolicySample(model, recording_issue=issue)
        if self.needs.cloud_field:
            row = replace(row, camera=camera, cloud=None, observation_timestamp_ns=stamp)
        return PolicySample(model, row)

    def stack_history(self, rows) -> dict[str, np.ndarray]:
        """模型线程按需组帧。首次预测与断段恢复时用首帧补齐，只对真实样本计算 FK。"""
        joints = {}
        if "arm_qpos" in self.features.joint_inputs:
            joints["arm_qpos"] = np.array([row.arm["qpos"][0] for row in rows])
        if "hand_qpos" in self.features.joint_inputs:
            joints["hand_qpos"] = np.array([row.hand["qpos"][0] for row in rows])
        arrays = self.features.measured(joints)
        missing = self.info.n_obs_steps - len(rows)
        if missing:
            indices = [0] * missing + list(range(len(rows)))
            arrays = {name: value[indices] for name, value in arrays.items()}
            rows = rows[:1] * missing + rows
        for name, channel in self.features.tactile_fields.items():
            arrays[name] = np.array([row.hand[f"tactile_{channel}"][0] for row in rows])
        if field := self.needs.cloud_field:
            arrays[field] = np.array([row.cloud[field] for row in rows])
        if self.needs.camera_fields:
            arrays["rgb"] = self._rgb_history(rows)
        arrays.update(self.camera_parameters)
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
