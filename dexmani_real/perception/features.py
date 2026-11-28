"""由实测关节批次构建策略特征；FK 实例归调用方独占。"""

from collections.abc import Collection, Mapping

import numpy as np

from dexmani_real.geometry.kinematics import ArmFK, HandFK, eef_poses
from dexmani_real.geometry.pose import encode_eef_pose
from dexmani_real.perception.hand_cloud import HandPointCloud, hand_geometry

HAND_FK_FIELDS = frozenset({"fingertip_xyz", "hand_pointcloud"})
ARM_OBSERVATION_FK_FIELDS = HAND_FK_FIELDS | {"eef_pose"}


def create_geometry(
    fields: Collection[str], hand_num_points: int,
) -> tuple[ArmFK | None, HandFK | None, HandPointCloud | None]:
    arm = ArmFK() if ARM_OBSERVATION_FK_FIELDS.intersection(fields) or "action_ee" in fields else None
    hand = cloud = None
    if HAND_FK_FIELDS.intersection(fields):
        hand = HandFK()
        if "hand_pointcloud" in fields:
            cloud = HandPointCloud(hand, hand_num_points)
    return arm, hand, cloud


def measured_features(
    fields: Collection[str], joints: Mapping[str, np.ndarray], *,
    arm_fk: ArmFK | None, hand_fk: HandFK | None, hand_cloud: HandPointCloud | None,
) -> dict[str, np.ndarray]:
    result = {}
    if "joint_state" in fields:
        result["joint_state"] = np.concatenate((joints["arm_qpos"], joints["hand_qpos"]), axis=1, dtype=np.float32)
    if arm_fk is not None and (hand_fk is not None or "eef_pose" in fields):
        poses = eef_poses(joints["arm_qpos"], arm_fk=arm_fk)
        if "eef_pose" in fields:
            result["eef_pose"] = encode_eef_pose(poses).astype(np.float32)
        if hand_fk is not None:
            result.update(hand_geometry(
                poses, joints["hand_qpos"], arm_fk=arm_fk, hand_fk=hand_fk,
                hand_cloud=hand_cloud, include_fingertips="fingertip_xyz" in fields,
            ))
    return result
