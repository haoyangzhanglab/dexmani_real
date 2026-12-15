"""采样策略与录制所需的观测，按检查点的字段和历史长度构造模型输入。"""

import time
from dataclasses import replace
from typing import Literal, cast

import numpy as np

from dexmani_real.geometry.camera import CameraSnapshot, camera_features, init_undistort_maps, pinhole_rgb
from dexmani_real.perception.features import OBSERVATION_FIELDS, RobotFeatures
from dexmani_real.robot.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.sensors.observation import RAW_RECORDING_NEEDS, Observation, ObservationNeeds, read_observation
from dexmani_real.sensors.streams import SensorChannels


class PolicyInputs:
    def __init__(self, info, runtime, *, record_raw: bool = False):
        self.info = info
        fields = info.observation_fields
        unknown = set(fields) - OBSERVATION_FIELDS
        if unknown:
            raise ValueError(f"Real has no live producer for requested modalities: {sorted(unknown)}")
        self.features = RobotFeatures(fields, runtime.hand_pointcloud.num_points)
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
            self.record_needs = replace(self.needs, camera_fields=RAW_RECORDING_NEEDS.camera_fields)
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
        self.last_rgb_sequence: int | None = None
        self.last_rgb: np.ndarray | None = None
        # Session 已按模型需求加载外参，固定相机参数无需逐帧入队。
        self.camera_parameters = camera_features(
            intrinsic=camera.color.matrix() if "camera_intrinsic" in fields else None,
            base_from_color=camera.T_xarm_base_from_color if "camera_extrinsic" in fields else None,
        )

    def read(self, channels, robot, payload: Literal["metadata", "model", "record"]) -> tuple[Observation, Observation]:
        """一次关节采样。就绪检查只读时间，预热和策略只取模型输入，录制时再取完整 RGB-D。"""
        # Raw 和直接使用 RGB 的模型共用相机帧。HOI 短时保持只影响物体点云。
        needs = self.record_needs if payload == "record" else self.needs
        row = read_observation(channels, robot, needs=needs, include_visual_payloads=payload != "metadata")
        if not self.record_raw:
            return row, row
        if self.scene_cloud is None and needs.camera_fields:
            # 写盘队列不持有派生载荷。
            return row, replace(row, cloud=None) if row.cloud is not None else row

        # 场景点云使用配套 RGB。仅录制需要相机时，待命期间也检查相机来源时间。
        fields = RAW_RECORDING_NEEDS.camera_fields if payload == "record" else ()
        camera = channels.read_camera(fields=fields)
        raw = replace(row, camera=camera, cloud=None, observation_timestamp_ns=time.monotonic_ns())
        return row, raw

    def extract_frame(self, row: Observation) -> dict[str, np.ndarray]:
        """从已通过本拍时效检查的观测中保留模型输入，避免历史窗口持有整帧传感器数据。"""
        values: dict[str, np.ndarray] = {}
        hand = cast(np.ndarray, row.hand)  # 策略部署要求启用 XHand。
        if "arm_qpos" in self.features.joint_inputs:
            values["arm_qpos"] = row.arm["qpos"][0].copy()
        if "hand_qpos" in self.features.joint_inputs:
            values["hand_qpos"] = hand["qpos"][0].copy()
        for name, channel in self.features.tactile_fields.items():
            # 独立复制，避免聚合视图持有稠密载荷。
            values[name] = hand[f"tactile_{channel}"][0].copy()
        if field := self.needs.cloud_field:
            values[field] = cast(dict, row.cloud)[field]
        if self.needs.camera_fields:
            camera = cast(dict, row.camera)
            sequence = camera["ring_sequence"]
            if self.last_rgb is None or sequence != self.last_rgb_sequence:
                self.last_rgb = pinhole_rgb(camera["rgb"], self.rgb_maps)
                self.last_rgb_sequence = sequence
            values["rgb"] = self.last_rgb
        for value in values.values():
            value.flags.writeable = False
        return values

    def stack_history(self, rows) -> dict[str, np.ndarray]:
        # 只对实际观测做 FK，预热、首拍和断段恢复都沿用首帧特征补齐历史。
        joint_inputs = self.features.joint_inputs
        joints = {name: np.array([row[name] for row in rows]) for name in joint_inputs}
        arrays = self.features.measured(joints)
        missing = self.info.n_obs_steps - len(rows)
        indices = [0] * missing + list(range(len(rows)))
        if missing > 0:
            arrays = {name: value[indices] for name, value in arrays.items()}
        # 大数组直接从原始帧拼接，避免先堆叠再补帧的二次复制。
        for name in rows[0].keys() - joint_inputs:
            arrays[name] = np.array([rows[i][name] for i in indices])
        for name, value in self.camera_parameters.items():
            arrays[name] = np.repeat(value[None], len(indices), axis=0)
        return {name: arrays[name] for name in self.info.observation_fields}
