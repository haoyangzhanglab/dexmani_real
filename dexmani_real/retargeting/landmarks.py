"""HTS 右手掌系、骨长标定与 XHand 几何目标。"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.config.teleop import HandRetargetingConfig
from dexmani_real.geometry.kinematics import HandFK
from dexmani_real.geometry.robot_model import HAND_DOF, XHAND_SDK_JOINT_NAMES

FINGER_CHAINS = np.arange(1, 21).reshape(5, 4)
BONE_PARENTS = FINGER_CHAINS - 1
BONE_PARENTS[:, 0] = 0


class HandGeometryRejected(ValueError):
    """当前输入无法定义可用的手部几何。"""


class PalmLandmarks:
    """一帧掌系关键点。每指四段依次为腕到指根、三段指骨，长度单位为米。"""

    def __init__(self, landmarks: np.ndarray):
        points = np.asarray(landmarks, dtype=np.float64)
        if points.shape != (21, 3) or not np.isfinite(points).all():
            raise HandGeometryRejected("right-hand landmarks must be finite with shape (21, 3)")
        bones = points[FINGER_CHAINS] - points[BONE_PARENTS]
        self.lengths = np.linalg.norm(bones, axis=2)
        if np.any(self.lengths < 0.002) or np.any(self.lengths > 0.18):
            raise HandGeometryRejected("hand bone lengths must be between 2 and 180 mm")

        forward = bones[2, 0] / self.lengths[2, 0]
        side = points[5] - points[17]
        self.palm_width = np.linalg.norm(side)
        side -= np.dot(side, forward) * forward
        span = np.linalg.norm(side)
        if span < 0.01:
            raise HandGeometryRejected("degenerate palm: projected MCP span is below 10 mm")
        side /= span
        rotation = np.column_stack((np.cross(side, forward), side, forward))
        self.points = (points - points[0]) @ rotation
        self.directions = (bones @ rotation) / self.lengths[..., None]


@dataclass(frozen=True, slots=True)
class HandAnchor:
    """相对映射的起点。人手估计和实测手姿都用 XHand 关节角表示。"""

    robot_qpos: np.ndarray
    human_qpos: np.ndarray
    palm_points: np.ndarray


FINGER_FRAME_NAMES = (
    ("right_hand_thumb_rota_link1", "right_hand_thumb_rota_link2"),
    ("right_hand_index_rota_link1", "right_hand_index_rota_link2"),
    ("right_hand_mid_link1", "right_hand_mid_link2"),
    ("right_hand_ring_link1", "right_hand_ring_link2"),
    ("right_hand_pinky_link1", "right_hand_pinky_link2"),
)


class HandGeometry:
    """从 XHand 中立位提取屈曲平面。只有拇指和食指额外包含基部关节。"""

    def __init__(self, fk: HandFK, limits: np.ndarray):
        model = fk.model
        frames = [
            (model.getFrameId(proximal), model.getFrameId(distal), tip)
            for (proximal, distal), tip in zip(FINGER_FRAME_NAMES, fk.fingertip_frame_ids, strict=True)
        ]
        self.frame_ids = tuple(fid for finger in frames for fid in finger)
        if max(self.frame_ids) >= model.nframes:
            raise ValueError("XHand retargeting frames are missing from the URDF")
        points, _ = fk.positions(np.zeros(HAND_DOF), self.frame_ids)
        positions = points.reshape(5, 3, 3)
        segments = np.diff(positions, axis=1)
        lengths = np.linalg.norm(segments, axis=2, keepdims=True)
        origins, axes = fk.neutral_joint_geometry()

        # 连杆所属关节即屈曲关节，再向上一级是基部关节。
        sdk = {model.getJointId(name): i for i, name in enumerate(XHAND_SDK_JOINT_NAMES)}
        flex = [(model.frames[a].parent, model.frames[b].parent) for a, b, _ in frames]
        self.flex_indices = np.array([(sdk[a], sdk[b]) for a, b in flex])
        self.flex_axes = axes[self.flex_indices]
        normals, distal = self.flex_axes[:, 0], self.flex_axes[:, 1]
        if not np.allclose(np.cross(normals, distal), 0, atol=1e-9):
            raise ValueError("XHand flexion axes must be parallel")
        if np.any(lengths <= 0) or not np.allclose(np.sum(segments * normals[:, None], axis=2), 0, atol=1e-9):
            raise ValueError("XHand target segments must lie in their flexion planes")
        self.flex_coupling = np.sum(normals * distal, axis=1)
        self.neutral_directions = segments / lengths
        self.limit_centers = limits.mean(axis=1)

        self.base_indices = np.array([sdk[model.parents[jid]] for jid, _ in flex[:2]])
        self.base_axes = axes[self.base_indices]
        thumb = positions[0, 0] - origins[self.base_indices[0]]
        vectors = np.array([thumb, segments[1, 0]])
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        self.base_directions = project_direction(vectors, self.base_axes)
        self.index_tangent = np.cross(self.base_axes[1], self.base_directions[1])


def project_direction(vectors: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """输入为单位方向或骨长加权平均方向；退化不产生任意替代方向。"""
    projected = vectors - np.sum(vectors * normals, axis=-1, keepdims=True) * normals
    norms = np.linalg.norm(projected, axis=-1, keepdims=True)
    if np.any(norms < 1e-6):
        raise HandGeometryRejected("hand direction projection is degenerate")
    return projected / norms


def signed_angle(initial: np.ndarray, target: np.ndarray, axis: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sum(axis * np.cross(initial, target), axis=-1), np.sum(initial * target, axis=-1))


@dataclass(frozen=True)
class HandCalibration:
    bone_lengths: np.ndarray
    palm_width: float

    @classmethod
    def from_measurements(
        cls, measurements: Sequence[np.ndarray] | np.ndarray, config: HandRetargetingConfig
    ) -> "HandCalibration":
        values = np.asarray(measurements, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 16 or not np.isfinite(values).all() or np.any(values <= 0):
            raise HandGeometryRejected("hand calibration samples require sixteen finite positive lengths")
        if len(values) < config.calibration_samples:
            raise ValueError(f"hand calibration requires {config.calibration_samples} frames")
        median = np.median(values, axis=0)
        relative_mad = np.median(np.abs(values - median), axis=0) / median
        if np.max(relative_mad) > config.calibration_max_relative_mad:
            raise ValueError("hand calibration bone lengths are unstable")
        return cls(median[:15].reshape(5, 3), float(median[15]))

    def _finger_directions(self, unit_bones: np.ndarray) -> np.ndarray:
        """拇指使用最后两段，其余手指合并远端两段。"""
        directions = unit_bones[:, [0, 2]]
        directions[0] = unit_bones[0, 1:]
        distal_lengths = self.bone_lengths[1:, 1:]
        # 按标定骨长加权并保持无量纲，便于统一判断投影退化。
        directions[1:, 1] = (
            np.sum(distal_lengths[:, :, None] * unit_bones[1:, 1:], axis=1) / distal_lengths.sum(axis=1)[:, None]
        )
        return directions

    def check_lengths(self, palm: PalmLandmarks, tolerance: float) -> None:
        if (
            np.any(np.abs(palm.lengths[:, 1:] / self.bone_lengths - 1) > tolerance)
            or abs(palm.palm_width / self.palm_width - 1) > tolerance
        ):
            raise HandGeometryRejected("hand bone lengths changed beyond the calibrated tolerance")

    def project_qpos(self, unit_bones: np.ndarray, geometry: HandGeometry) -> np.ndarray:
        """将 HTS 骨段方向投影为 SDK 顺序的 XHand 关节角。"""
        directions = self._finger_directions(unit_bones)
        base = project_direction(unit_bones[0, 0], geometry.base_axes[0])
        angles = np.empty(2)
        angles[0] = signed_angle(geometry.base_directions[0], base, geometry.base_axes[0])
        # 两段共同确定无向屈曲平面，避免近端跨 90° 时方位翻转。
        index = directions[1]
        c = index @ geometry.base_directions[1]
        s = index @ geometry.index_tangent
        x = float(np.sum(c * c - s * s))
        y = float(2 * np.sum(c * s))
        if np.hypot(x, y) < 1e-12:
            raise HandGeometryRejected("index flexion plane is degenerate")
        angles[1] = 0.5 * np.arctan2(y, x)
        # 骨段按行存放，右乘 R 即撤销拇指、食指各自的基部旋转。
        directions[:2] = directions[:2] @ Rotation.from_rotvec(angles[:, None] * geometry.base_axes).as_matrix()
        directions = project_direction(directions, geometry.flex_axes[:, :1])
        # 平行轴使远段绝对角可直接减去近端旋转；保留反向轴符号。
        flex = signed_angle(geometry.neutral_directions, directions, geometry.flex_axes)
        flex[:, 1] -= geometry.flex_coupling * flex[:, 0]
        requested_q = np.empty_like(geometry.limit_centers)
        requested_q[geometry.base_indices] = angles
        requested_q[geometry.flex_indices] = flex
        # 选择离操作区间最近的 2π 分支；保留越限请求的任务空间信息。
        center = geometry.limit_centers
        return center + np.arctan2(np.sin(requested_q - center), np.cos(requested_q - center))
