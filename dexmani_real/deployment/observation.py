"""从已校验的传感快照构造策略观测。"""

import cv2
import numpy as np

from dexmani_real.geometry.camera import (
    camera_extrinsic_cv,
    init_undistort_maps,
    remap_image,
)
from dexmani_real.geometry.kinematics import (
    ArmFK,
    HandFK,
    eef_poses,
)
from dexmani_real.geometry.pose import encode_eef_pose
from dexmani_real.perception.hand_cloud import HandPointCloud, hand_geometry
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
        self.hand_fk = self.hand_cloud = None
        if {"fingertip_xyz", "hand_pointcloud"}.intersection(fields):
            self.hand_fk = HandFK()
            if "hand_pointcloud" in fields:
                self.hand_cloud = HandPointCloud(self.hand_fk, runtime.hand_pointcloud.num_points)
        self.arm_fk = ArmFK() if self.hand_fk is not None or "eef_pose" in fields else None
        self.joint_devices = []
        if self.arm_fk is not None or "joint_state" in fields:
            self.joint_devices.append("arm")
        if self.hand_fk is not None or "joint_state" in fields:
            self.joint_devices.append("hand")

    def project(self, row):
        values = {}
        for device in self.joint_devices:
            qpos = getattr(row, device)["qpos"][0]
            values[f"{device}_qpos"] = qpos.copy()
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
                    self.last_rgb = remap_image(
                        row.camera["rgb"], self.rgb_maps, interpolation=cv2.INTER_LINEAR,
                    )
                    self.last_rgb_sequence = sequence
                values[name] = self.last_rgb
        for value in values.values():
            value.flags.writeable = False
        return values

    def configure_camera(self, camera) -> None:
        self.camera_parameters.clear()
        self.rgb_maps = init_undistort_maps(camera.color) if "rgb" in self.fields else None
        self.last_rgb_sequence = None
        self.last_rgb = None
        for name in self.fields:
            if name == "camera_intrinsic":
                values = camera.color.matrix(dtype=np.float32).ravel()
            elif name == "camera_extrinsic":
                values = camera_extrinsic_cv(camera.T_xarm_base_from_color)
            else:
                continue
            values.setflags(write=False)
            self.camera_parameters[name] = values

    def build(self, rows):
        fields = self.fields
        # project 已选好所需载荷；每个字段只拼接一次，关节批次同时服务状态与 FK。
        arrays = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
        if "joint_state" in fields:
            arrays["joint_state"] = np.concatenate(
                (arrays["arm_qpos"], arrays["hand_qpos"]), axis=1, dtype=np.float32,
            )
        for name, values in self.camera_parameters.items():
            arrays[name] = np.broadcast_to(values, (len(rows), values.size)).copy()

        if self.arm_fk is not None:
            poses = eef_poses(arrays["arm_qpos"], arm_fk=self.arm_fk)
            if "eef_pose" in fields:
                arrays["eef_pose"] = encode_eef_pose(poses).astype(np.float32)
            if self.hand_fk is not None:
                arrays.update(hand_geometry(
                    poses, arrays["hand_qpos"],
                    arm_fk=self.arm_fk, hand_fk=self.hand_fk,
                    hand_cloud=self.hand_cloud,
                    include_fingertips="fingertip_xyz" in fields,
                ))

        return {name: arrays[name] for name in fields}
