"""导出和部署共用的策略特征；FK 实例归调用方独占。"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.configs.perception import HOI_NUM_POINTS
from dexmani_real.configs.xhand import FEEDBACK_HZ
from dexmani_real.devices.hand.feedback import TACTILE_SCALE_DIVISOR
from dexmani_real.geometry.camera import NATIVE_RGBD, DepthProjector, init_undistort_maps, pinhole_rgb
from dexmani_real.geometry.kinematics import ArmFK, HandFK
from dexmani_real.geometry.pose import encode_eef_pose
from dexmani_real.geometry.robot_model import ARM_DOF
from dexmani_real.geometry.sampling import transform_point_segments, validate_point_segments
from dexmani_real.paths import ASSET_DIR
from dexmani_real.perception.hoi import geometry_id
from dexmani_real.perception.pointcloud import PointCloudProcessor, scene_metadata

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig

HAND_TEMPLATE_DIR = ASSET_DIR / "pointcloud_template" / "hand"
JOINT_INPUTS = ("arm_qpos", "hand_qpos")
HAND_FK_FIELDS = ("fingertip_xyz", "hand_pointcloud")
CAMERA_CLOCKS = {
    "rgb": "rgb_timestamp_ns",
    "depth": "depth_timestamp_ns",
    "point_cloud": "timestamp_ns",
    "object_pointcloud": "timestamp_ns",
}
TACTILE_CHANNEL_BY_FIELD = {"finger_tactile_force": "aggregate", "taxel_tactile_force": "dense"}
ALIGNMENT_RULES = {
    "reference": "min_latest_visible",
    "joint_interpolation": "linear_bracket_2_periods",
    "tactile_sampling": "last_valid_per_finger",
}
ACTION_SEMANTICS = {
    "arm_action_semantics": "q_goal_first_servo_accepted",
    "hand_action_semantics": "q_goal_sdk_write_acknowledged",
}
ACTION_FIELDS = ("action", "action_ee")
# 导出按此顺序写入。在线模型沿用检查点中的顺序，不直接接收深度或动作。
VISUAL_FIELDS = ("rgb", "depth", "camera_intrinsic", "camera_extrinsic", "point_cloud", "object_pointcloud")
FEATURE_FIELDS = ("joint_state", *ACTION_FIELDS, "eef_pose", *HAND_FK_FIELDS, *TACTILE_CHANNEL_BY_FIELD, *VISUAL_FIELDS)
OBSERVATION_FIELDS = set(FEATURE_FIELDS) - {"depth", *ACTION_FIELDS}


def required_joints(fields: Collection[str]) -> tuple[str, ...]:
    """实测关节按臂、手排序。动作由已提交目标生成，不依赖实测值。"""
    if "joint_state" in fields or any(name in fields for name in HAND_FK_FIELDS):
        return JOINT_INPUTS
    return ("arm_qpos",) if "eef_pose" in fields else ()


def action_metadata(name):
    return {
        "schema_version": SCHEMA_VERSION,
        "observation_timing": "before_action",
        **ACTION_SEMANTICS,
        "geometry": "xarm7_rad_xhand_rad" if name == "action" else "base_xyz_m_rot6d_xhand_rad",
    }


def hand_pointcloud_shape(spec: object) -> tuple[int, int]:
    """每帧按模板点序输出 XYZ，点数由本次实验的手模板决定。"""
    count = spec.get("num_points") if isinstance(spec, dict) else None
    if type(count) is not int or count <= 0:
        raise ValueError("hand_pointcloud requires a positive integer num_points")
    return count, 3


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
    identity = geometry_id(
        np.asarray(names.tolist(), dtype="<U"), offsets.astype("<i8", copy=False), points.astype("<f4", copy=False)
    )
    return points, offsets, frames, identity


class RobotFeatures:
    """为一组固定特征持有独立的 FK 缓冲和手部模板。"""

    def __init__(self, fields: Collection[str], hand_num_points: int):
        self.hoi = "object_pointcloud" in fields
        self.scene = "point_cloud" in fields
        if self.hoi and self.scene:
            raise ValueError("场景点云和物体点云使用不同的配图时间，请分别导出")
        self.fields = fields
        self.rgb = "rgb" in fields
        self.depth = "depth" in fields
        self.cloud_field = "object_pointcloud" if self.hoi else "point_cloud" if self.scene else None
        self.need_rgb = self.rgb or self.scene
        self.has_actions = any(name in fields for name in ACTION_FIELDS)
        self.tactile_fields = {name: channel for name, channel in TACTILE_CHANNEL_BY_FIELD.items() if name in fields}
        self.joint_inputs = required_joints(fields)
        self.fk_inputs = required_joints(set(fields) - {"joint_state"})
        self.streams = {key.removesuffix("_qpos") for key in self.joint_inputs}
        if self.tactile_fields:
            self.streams.add("hand")
        # 同时依赖两路图像时按较早的通道时钟配对，常量内外参不引入相机流。
        clocks = {CAMERA_CLOCKS[name] for name in fields if name in CAMERA_CLOCKS}
        self.camera_clock = "timestamp_ns" if len(clocks) > 1 else next(iter(clocks), None)
        if self.camera_clock:
            self.streams.add("camera")
        # action_ee 用已提交目标单独做 FK，不要求测量关节列。
        if self.fk_inputs or "action_ee" in fields:
            self.arm_fk = ArmFK()
        if "hand_qpos" in self.fk_inputs:
            self.hand_fk = HandFK()
            tips = self.hand_fk.fingertip_frame_ids if "fingertip_xyz" in fields else ()
            self.tip_count = len(tips)
            self.frame_ids = tips
            if "hand_pointcloud" in fields:
                self.points, self.offsets, links, self.template_id = load_hand_template(self.hand_fk, hand_num_points)
                self.frame_ids += links

    def configure_camera(self, camera, pointcloud, table_plane):
        """固定本次采集的相机参数，场景云和深度共享投影。"""
        self.processor = PointCloudProcessor(camera, pointcloud, table_plane) if self.scene else None
        self.projector = DepthProjector(camera) if self.scene or self.depth else None
        self.maps = self.projector.maps if self.projector else init_undistort_maps(camera.color)

    def image(self, frame):
        """同一帧只校正和投影一次。场景为空时丢弃整组视觉特征。"""
        image = {}
        if self.need_rgb:
            rgb = pinhole_rgb(frame["rgb"], self.maps)
            if self.rgb:
                image["rgb"] = rgb
        if self.projector:
            projection = self.projector.project(frame["depth"])
            if self.depth:
                image["depth"] = projection.color_counts()
            if self.processor:
                points = self.processor.process_projected(projection, rgb)
                if not len(points):
                    return None
                image["point_cloud"] = points
        return image

    def processing_metadata(self, runtime: RealConfig, table_plane, *, rgb_shape=None) -> dict[str, dict]:
        """训练只保留所选字段的处理参数。"""
        metadata: dict[str, dict] = {}
        if rgb_shape is not None or self.depth:
            image = {
                "source": "hoi_camera_sequence" if self.hoi else "camera_sequence",
                "max_age_s": float(runtime.camera.max_frame_age_s),
            }
            if rgb_shape is not None:
                metadata["rgb"] = {"size": list(rgb_shape), "geometry": "pinhole", **image}
            if self.depth:
                metadata["depth"] = {**image, "geometry": "color_pinhole_z", "depth_geometry": NATIVE_RGBD}
        for name in self.tactile_fields:
            metadata[name] = {"max_age_s": runtime.hand.tactile_max_age_s, "scale_divisor": TACTILE_SCALE_DIVISOR}
        if self.scene:
            metadata["point_cloud"] = scene_metadata(runtime.pointcloud, table_plane)
            metadata["point_cloud"]["max_age_s"] = float(runtime.camera.max_frame_age_s)
        if "hand_pointcloud" in self.fields:
            metadata["hand_pointcloud"] = {"num_points": len(self.points), "template_id": self.template_id}
        if self.hoi:
            metadata["object_pointcloud"] = {
                "depth_geometry": NATIVE_RGBD,
                "num_points": HOI_NUM_POINTS,
                "max_age_s": runtime.execution.hoi_max_age_s,
            }

        alignment: dict = {
            **ALIGNMENT_RULES,
            "joints": list(self.joint_inputs),
            "tactile": list(self.tactile_fields.values()),
        }
        if "arm" in self.streams:
            alignment["arm_hz"] = runtime.arm.feedback_hz
            alignment["arm_max_age_s"] = runtime.arm.feedback_max_age_s
        if "hand" in self.streams:
            alignment["hand_hz"] = FEEDBACK_HZ
            alignment["hand_max_age_s"] = runtime.hand.feedback_max_age_s
        if "camera" in self.streams:
            alignment.update(
                camera_clock=self.camera_clock,
                camera_hz=runtime.camera.fps,
                image="tracked_source" if self.hoi else "nearest",
                max_offset_periods=1,
            )
        for name in self.fields:
            if name in ACTION_FIELDS:
                metadata[name] = action_metadata(name)
            else:
                metadata.setdefault(name, {}).update(alignment=alignment, schema_version=SCHEMA_VERSION)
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
            if "hand_qpos" in self.fk_inputs:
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
