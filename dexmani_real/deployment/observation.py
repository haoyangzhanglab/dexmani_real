"""从已校验的传感快照构造策略观测。"""

import numpy as np

from dexmani_real.geometry.camera import (
    camera_features,
    init_undistort_maps,
    pinhole_rgb,
)
from dexmani_real.perception.features import create_geometry, measured_features
from dexmani_real.runtime.observation import ObservationNeeds

OBSERVATION_FIELDS = {
    "object_pointcloud", "joint_state", "eef_pose", "fingertip_xyz", "hand_pointcloud",
    "finger_tactile_force", "taxel_tactile_force", "point_cloud", "rgb",
    "camera_intrinsic", "camera_extrinsic",
}


class ObservationBuilder:
    last_rgb_sequence: int | None
    last_rgb: np.ndarray | None

    def __init__(self, info, runtime):
        fields = self.fields = tuple(info.observation_fields)
        unknown = set(fields) - OBSERVATION_FIELDS
        if unknown:
            raise ValueError(f"Real has no live producer for requested modalities: {sorted(unknown)}")
        self.needs = ObservationNeeds(
            hoi="object_pointcloud" in fields,
            camera_fields=("rgb",) if "rgb" in fields else (),
            point_cloud="point_cloud" in fields,
            required_tactile=tuple(channel for name, channel in (
                ("finger_tactile_force", "aggregate"), ("taxel_tactile_force", "dense"),
            ) if name in fields),
        )
        self.camera_static = bool({"camera_intrinsic", "camera_extrinsic"}.intersection(fields))
        self.camera_parameters = {}
        self.arm_fk, self.hand_fk, self.hand_cloud = create_geometry(fields, runtime.hand_pointcloud.num_points)

    def project(self, row):
        values = {}
        if self.arm_fk is not None or "joint_state" in self.fields:
            values["arm_qpos"] = row.arm["qpos"][0].copy()
        if self.hand_fk is not None or "joint_state" in self.fields:
            values["hand_qpos"] = row.hand["qpos"][0].copy()
        # Ring 快照独立持有原始大数组，RGB 矫正结果单独进入模型历史。
        for name in self.fields:
            if name == "finger_tactile_force":
                # 两种触觉已为 SDK / 255；独立复制避免聚合视图持有稠密载荷。
                values[name] = row.hand["tactile_aggregate"][0].copy()
            elif name == "taxel_tactile_force":
                values[name] = row.hand["tactile_dense"][0].copy()
            elif name == "object_pointcloud":
                values[name] = row.hoi["object_pointcloud"]
            elif name == "point_cloud":
                values[name] = row.point_cloud
            elif name == "rgb":
                sequence = row.camera["ring_sequence"]
                if sequence != self.last_rgb_sequence:
                    self.last_rgb = pinhole_rgb(row.camera["rgb"], self.rgb_maps)
                    self.last_rgb_sequence = sequence
                values[name] = self.last_rgb
        for value in values.values():
            value.flags.writeable = False
        return values

    def configure_camera(self, camera) -> None:
        self.rgb_maps = init_undistort_maps(camera.color) if "rgb" in self.fields else None
        self.last_rgb_sequence = None
        self.last_rgb = None
        extrinsic = camera.T_xarm_base_from_color if "camera_extrinsic" in self.fields else None
        if "camera_extrinsic" in self.fields and extrinsic is None:
            raise ValueError("camera_extrinsic requires camera extrinsics")
        self.camera_parameters = camera_features(
            intrinsic=camera.color.matrix() if "camera_intrinsic" in self.fields else None,
            base_from_color=extrinsic,
        )
        for values in self.camera_parameters.values():
            values.setflags(write=False)

    def build(self, rows):
        fields = self.fields
        # project 已选好所需载荷；每个字段只拼接一次，关节批次同时服务状态与 FK。
        arrays = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
        arrays.update(measured_features(
            fields, arrays, arm_fk=self.arm_fk, hand_fk=self.hand_fk, hand_cloud=self.hand_cloud,
        ))
        for name, values in self.camera_parameters.items():
            arrays[name] = np.broadcast_to(values, (len(rows), values.size)).copy()

        return {name: arrays[name] for name in fields}
