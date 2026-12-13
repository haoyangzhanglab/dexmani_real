"""导出和部署共用的策略特征；FK 实例归调用方独占。"""

from collections.abc import Collection, Mapping

import numpy as np

from dexmani_real.geometry.kinematics import ArmFK, HandFK, eef_poses
from dexmani_real.geometry.pose import encode_eef_pose
from dexmani_real.perception.hand_cloud import HandPointCloud

HAND_FK_FIELDS = frozenset({"fingertip_xyz", "hand_pointcloud"})
ARM_OBSERVATION_FK_FIELDS = HAND_FK_FIELDS | {"eef_pose"}
JOINT_INPUTS = ("arm_qpos", "hand_qpos")
TACTILE_CHANNEL_BY_FIELD = {"finger_tactile_force": "aggregate", "taxel_tactile_force": "dense"}


class RobotFeatures:
    """为一组固定特征持有独立的 FK 缓冲和手部模板。"""

    def __init__(self, fields: Collection[str], hand_num_points: int):
        self.fields = fields
        self.fk_inputs: tuple[str, ...] = ()
        if HAND_FK_FIELDS.intersection(fields):
            self.fk_inputs = JOINT_INPUTS
        elif "eef_pose" in fields:
            self.fk_inputs = ("arm_qpos",)
        self.joint_inputs = JOINT_INPUTS if "joint_state" in fields else self.fk_inputs
        # action_ee 用已提交目标单独做 FK，不要求测量关节列。
        if self.fk_inputs or "action_ee" in fields:
            self.arm_fk = ArmFK()
        if "hand_qpos" in self.fk_inputs:
            self.hand_fk = HandFK()
            self.cloud = HandPointCloud(self.hand_fk, hand_num_points) if "hand_pointcloud" in fields else None
            tips = self.hand_fk.fingertip_frame_ids if "fingertip_xyz" in fields else ()
            self.tip_count = len(tips)
            self.frame_ids = tips + (self.cloud.frame_ids if self.cloud is not None else ())

    def measured(self, joints: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        result = {}
        if "joint_state" in self.fields:
            result["joint_state"] = np.concatenate((joints["arm_qpos"], joints["hand_qpos"]), axis=1, dtype=np.float32)
        if self.fk_inputs:
            poses = eef_poses(joints["arm_qpos"], arm_fk=self.arm_fk)
            if "eef_pose" in self.fields:
                result["eef_pose"] = encode_eef_pose(poses).astype(np.float32)
            if "hand_qpos" in self.fk_inputs:
                result.update(self.hand_geometry(poses, joints["hand_qpos"]))
        return result

    def hand_geometry(self, poses: np.ndarray, hand_qpos: np.ndarray) -> dict[str, np.ndarray]:
        """指尖和表面点共享一次手部 FK，保持模板点序和 SDK 手指顺序。"""
        placements = np.empty((len(poses), len(self.frame_ids), 4, 4))
        for qpos, out in zip(hand_qpos, placements, strict=True):
            self.hand_fk.forward(qpos, self.frame_ids, out=out)
        base_from_hand = poses @ self.arm_fk.eef_from_handbase
        links = base_from_hand[:, None] @ placements
        result = {}
        if self.tip_count:
            result["fingertip_xyz"] = links[:, :self.tip_count, :3, 3].astype(np.float32)
        if self.cloud is not None:
            result["hand_pointcloud"] = self.cloud.transform_batch(links[:, self.tip_count:])
        return result
