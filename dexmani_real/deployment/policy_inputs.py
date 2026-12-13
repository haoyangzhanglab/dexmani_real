"""从已校验的传感快照构造策略观测。"""

import numpy as np

from dexmani_real.geometry.camera import (
    CameraSnapshot,
    camera_features,
    init_undistort_maps,
    pinhole_rgb,
)
from dexmani_real.perception.features import (
    ARM_OBSERVATION_FK_FIELDS,
    TACTILE_CHANNEL_BY_FIELD,
    RobotFeatures,
)
from dexmani_real.runtime.observation import ObservationNeeds

OBSERVATION_FIELDS = {
    "object_pointcloud", "joint_state", *ARM_OBSERVATION_FK_FIELDS,
    *TACTILE_CHANNEL_BY_FIELD, "point_cloud", "rgb",
    "camera_intrinsic", "camera_extrinsic",
}


class ObservationBuilder:
    def __init__(self, info, runtime):
        self.info = info
        fields = info.observation_fields
        unknown = set(fields) - OBSERVATION_FIELDS
        if unknown:
            raise ValueError(f"Real has no live producer for requested modalities: {sorted(unknown)}")
        self.tactile_fields = {name: channel for name, channel in TACTILE_CHANNEL_BY_FIELD.items() if name in fields}
        self.needs = ObservationNeeds(
            # 部署预检已排除两种点云混用。
            cloud_field=next((name for name in ("object_pointcloud", "point_cloud") if name in fields), None),
            camera_fields=("rgb",) if "rgb" in fields else (),
            required_tactile=tuple(self.tactile_fields.values()),
        )
        # 只读取固定内外参的模型在启动后即可关闭相机。
        self.stream_camera = bool(self.needs.camera_fields or self.needs.cloud_field)
        self.needs_camera = self.stream_camera or "camera_intrinsic" in fields or "camera_extrinsic" in fields
        self.camera_parameters = {}
        self.geometry = RobotFeatures(fields, runtime.hand_pointcloud.num_points)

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

    def project(self, row):
        values = {}
        if "arm_qpos" in self.geometry.joint_inputs:
            values["arm_qpos"] = row.arm["qpos"][0].copy()
        if "hand_qpos" in self.geometry.joint_inputs:
            values["hand_qpos"] = row.hand["qpos"][0].copy()
        for name, channel in self.tactile_fields.items():
            # 独立复制，避免聚合视图持有稠密载荷。
            values[name] = row.hand[f"tactile_{channel}"][0].copy()
        if self.needs.cloud_field:
            values[self.needs.cloud_field] = row.point_cloud
        if self.needs.camera_fields:
            sequence = row.camera["ring_sequence"]
            if sequence != self.last_rgb_sequence:
                self.last_rgb = pinhole_rgb(row.camera["rgb"], self.rgb_maps)
                self.last_rgb_sequence = sequence
            values["rgb"] = self.last_rgb
        for value in values.values():
            value.flags.writeable = False
        return values

    def build(self, rows):
        # 只对实际观测做 FK，预热、首拍和断段恢复都沿用首帧特征补齐历史。
        joint_inputs = self.geometry.joint_inputs
        joints = {name: np.stack([row[name] for row in rows]) for name in joint_inputs}
        arrays = self.geometry.measured(joints)
        indices = list(range(len(rows)))
        missing = self.info.n_obs_steps - len(rows)
        if missing > 0:
            indices = [0] * missing + indices
            arrays = {name: value[indices] for name, value in arrays.items()}
        # 大数组直接从原始帧拼接，避免先堆叠再补帧的二次复制。
        for name in rows[0].keys() - joint_inputs:
            arrays[name] = np.stack([rows[i][name] for i in indices])
        for name, value in self.camera_parameters.items():
            arrays[name] = np.repeat(value[None], len(indices), axis=0)
        return {name: arrays[name] for name in self.info.observation_fields}
