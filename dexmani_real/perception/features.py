"""导出和部署共用的策略特征；FK 实例归调用方独占。"""

from collections.abc import Collection, Mapping
from pathlib import Path

import numpy as np

from dexmani_real.configs.perception import HOI_NUM_POINTS
from dexmani_real.configs.real import RealConfig
from dexmani_real.devices.hand.feedback import TACTILE_SCALE_DIVISOR
from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.geometry.kinematics import ArmFK, HandFK
from dexmani_real.geometry.pose import encode_eef_pose
from dexmani_real.geometry.robot_model import ARM_DOF
from dexmani_real.geometry.sampling import transform_point_segments, validate_point_segments
from dexmani_real.paths import ASSET_DIR
from dexmani_real.perception.pointcloud import scene_metadata

HAND_TEMPLATE_DIR = ASSET_DIR / "pointcloud_template" / "hand"
JOINT_INPUTS = ("arm_qpos", "hand_qpos")
HAND_FK_FIELDS = ("fingertip_xyz", "hand_pointcloud")
TACTILE_CHANNEL_BY_FIELD = {"finger_tactile_force": "aggregate", "taxel_tactile_force": "dense"}
ACTION_FIELDS = ("action", "action_ee")
# 需要解码 RGB 或读取深度的字段。物体点云由 HOI 位姿和模板重建。
RGBD_FIELDS = {"rgb", "depth", "point_cloud"}
# 导出按此顺序写入。在线模型沿用检查点中的顺序，不直接接收深度或动作。
VISUAL_FIELDS = ("rgb", "depth", "camera_intrinsic", "camera_extrinsic", "point_cloud", "object_pointcloud")
FEATURE_FIELDS = ("joint_state", *ACTION_FIELDS, "eef_pose", *HAND_FK_FIELDS, *TACTILE_CHANNEL_BY_FIELD, *VISUAL_FIELDS)
OBSERVATION_FIELDS = set(FEATURE_FIELDS) - {"depth", *ACTION_FIELDS}


def image_source(fields: Collection[str]) -> str:
    """场景云和图像始终同源。仅物体云配图时才沿用跟踪锚点。"""
    return "hoi_camera_sequence" if "object_pointcloud" in fields and "point_cloud" not in fields else "camera_sequence"


def check_rgb_source(source: str | None, expected: str) -> None:
    """只有明确记录的配图来源才能用于判断错配。"""
    if source is not None and source != expected:
        raise ValueError(f"RGB 来源 {source} 与模型所需 {expected} 不符，请按模型输入用 --fields 单独导出")


def hand_template_path(num_points: int, directory: Path = HAND_TEMPLATE_DIR) -> Path:
    if type(num_points) is not int or num_points < 1:
        raise ValueError("hand template num_points must be a positive integer")
    return directory / f"hand_{num_points}.npz"


def load_hand_template(fk: HandFK, num_points: int):
    """模板中的 link 顺序决定 FK 帧顺序，点序在所有观测中固定。"""
    path = hand_template_path(num_points)
    with np.load(path, allow_pickle=False) as template:
        points, names, offsets = template["points"], template["part_names"], template["part_offsets"]
    validate_point_segments(points, names, offsets, num_points=num_points, label=str(path))
    frames = tuple(fk.model.getFrameId(name) for name in names.tolist())
    if max(frames) >= fk.model.nframes:
        raise ValueError(f"Hand template names a link missing from the FK model: {path}")
    return points, offsets, frames


class RobotFeatures:
    """为一组固定特征持有独立的 FK 缓冲和手部模板。"""

    def __init__(self, fields: Collection[str], hand_num_points: int):
        self.fields = fields
        self.image_source = image_source(fields)
        self.has_actions = any(name in fields for name in ACTION_FIELDS)
        self.tactile_fields = {name: channel for name, channel in TACTILE_CHANNEL_BY_FIELD.items() if name in fields}
        self.needs_hand_fk = any(name in fields for name in HAND_FK_FIELDS)
        self.fk_inputs: tuple[str, ...] = ("arm_qpos",) if "eef_pose" in fields else ()
        if self.needs_hand_fk:
            self.fk_inputs = JOINT_INPUTS
        self.joint_inputs = JOINT_INPUTS if "joint_state" in fields else self.fk_inputs
        # action_ee 用已提交目标单独做 FK，不要求测量关节列。
        if self.fk_inputs or "action_ee" in fields:
            self.arm_fk = ArmFK()
        if self.needs_hand_fk:
            self.hand_fk = HandFK()
            tips = self.hand_fk.fingertip_frame_ids if "fingertip_xyz" in fields else ()
            self.tip_count = len(tips)
            self.frame_ids = tips
            if "hand_pointcloud" in fields:
                self.points, self.offsets, links = load_hand_template(self.hand_fk, hand_num_points)
                self.frame_ids += links

    def processing_metadata(self, runtime: RealConfig, table_plane, *, rgb_shape=None) -> dict[str, dict]:
        """训练只保留所选字段的处理参数。"""
        metadata: dict[str, dict] = {}
        if rgb_shape is not None:
            metadata["rgb"] = {
                "size": list(rgb_shape),
                "geometry": "pinhole",
                "source": self.image_source,
                "max_age_s": float(runtime.camera.max_frame_age_s),
            }
        if "depth" in self.fields:
            held = self.image_source == "hoi_camera_sequence"
            age = runtime.execution.hoi_max_age_s if held else runtime.camera.max_frame_age_s
            metadata["depth"] = {
                "source": self.image_source,
                "max_age_s": float(age),
                "geometry": "color_pinhole_z",
                "depth_geometry": NATIVE_RGBD,
            }
        for name in self.tactile_fields:
            metadata[name] = {"max_age_s": runtime.hand.tactile_max_age_s, "scale_divisor": TACTILE_SCALE_DIVISOR}
        if "point_cloud" in self.fields:
            metadata["point_cloud"] = scene_metadata(runtime.pointcloud, table_plane)
            metadata["point_cloud"]["max_age_s"] = float(runtime.camera.max_frame_age_s)
        if "hand_pointcloud" in self.fields:
            metadata["hand_pointcloud"] = {"num_points": len(self.points)}
        if "object_pointcloud" in self.fields:
            metadata["object_pointcloud"] = {
                "depth_geometry": NATIVE_RGBD,
                "num_points": HOI_NUM_POINTS,
                "max_age_s": runtime.execution.hoi_max_age_s,
            }
        return metadata

    def actions(self, targets: np.ndarray) -> dict[str, np.ndarray]:
        """将完整提交的臂手关节目标转换为绝对动作。实测状态不参与动作 FK。"""
        result = {}
        if "action" in self.fields:
            result["action"] = targets.astype(np.float32)
        if "action_ee" in self.fields:
            poses = self.arm_fk.forward_batch(targets[:, :ARM_DOF])
            result["action_ee"] = np.concatenate(
                (encode_eef_pose(poses), targets[:, ARM_DOF:]), axis=1, dtype=np.float32
            )
        return result

    def measured(self, joints: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        result = {}
        if "joint_state" in self.fields:
            result["joint_state"] = np.concatenate((joints["arm_qpos"], joints["hand_qpos"]), axis=1, dtype=np.float32)
        if self.fk_inputs:
            poses = self.arm_fk.forward_batch(joints["arm_qpos"])
            if "eef_pose" in self.fields:
                result["eef_pose"] = encode_eef_pose(poses).astype(np.float32)
            if self.needs_hand_fk:
                result.update(self.hand_geometry(poses, joints["hand_qpos"]))
        return result

    def hand_geometry(self, poses: np.ndarray, hand_qpos: np.ndarray) -> dict[str, np.ndarray]:
        """指尖和表面点共享一次手部 FK，保持模板点序和 SDK 手指顺序。"""
        placements = np.array([self.hand_fk.forward(q, self.frame_ids) for q in hand_qpos])
        base_from_hand = poses @ self.arm_fk.eef_from_handbase
        links = base_from_hand[:, None] @ placements
        result = {}
        if self.tip_count:
            result["fingertip_xyz"] = links[:, : self.tip_count, :3, 3].astype(np.float32)
        if "hand_pointcloud" in self.fields:
            result["hand_pointcloud"] = transform_point_segments(self.points, self.offsets, links[:, self.tip_count :])
        return result
