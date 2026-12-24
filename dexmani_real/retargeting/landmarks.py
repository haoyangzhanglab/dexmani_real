"""从 HTS 右手 21 点提取与相机位置、手腕朝向无关的掌系手形。"""

from dataclasses import dataclass

import numpy as np

from dexmani_real.configs.control.retargeting import DEFAULT_LANDMARKS, LandmarkConfig
from dexmani_real.kinematics.robot_model import HandTargetRejected

FINGERS = np.arange(1, 21).reshape(5, 4)
PARENTS = FINGERS - 1
PARENTS[:, 0] = 0


@dataclass(frozen=True, slots=True)
class HandShape:
    """操作者掌系下的原始手形。恢复窗口和相对零点共用同一份观测。"""

    vectors: np.ndarray  # 五条腕尖向量，m
    posture: np.ndarray  # 对应 SDK 关节 2–11 的人手角度，rad
    directions: np.ndarray  # 拇指 IP、长指 DIP 到指尖的单位向量
    thumb_length: float
    gaps: np.ndarray

    def thumb_vector(self, length: float) -> np.ndarray:
        """按拇指链长换算腕尖向量，锚定和跟随使用同一尺度。"""
        return self.vectors[0] * (length / self.thumb_length)


def tip_gaps(tips: np.ndarray) -> np.ndarray:
    return np.linalg.norm(tips[0] - tips[1:], axis=1)


def _palm_bones(landmarks: np.ndarray, config: LandmarkConfig) -> tuple[np.ndarray, np.ndarray]:
    """每指从腕根起的四段骨向量及长度，单位 m。"""
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (21, 3):
        raise HandTargetRejected("right-hand landmarks must have shape (21, 3)")
    bones = points[FINGERS] - points[PARENTS]
    lengths = np.linalg.norm(bones, axis=2)
    if not ((lengths >= config.min_bone_m) & (lengths <= config.max_bone_m)).all():
        raise HandTargetRejected(
            f"hand bone lengths must be finite and in [{config.min_bone_m}, {config.max_bone_m}] m"
        )

    # 中指根方向对应掌系 +Z，小指根指向食指根对应 +Y。
    forward = bones[2, 0] / lengths[2, 0]
    side = points[5] - points[17]
    side -= np.dot(side, forward) * forward
    span = np.linalg.norm(side)
    if span < config.min_palm_span_m:
        raise HandTargetRejected(f"degenerate palm: projected MCP span is below {config.min_palm_span_m} m")
    side /= span
    basis = np.column_stack((np.cross(side, forward), side, forward))
    return bones @ basis, lengths


def extract_hand_shape(landmarks: np.ndarray, config: LandmarkConfig = DEFAULT_LANDMARKS) -> HandShape:
    """校验并提取掌系手形。长指合并 PIP 以后的两节，保留屈伸和外展正负号。"""
    bones, lengths = _palm_bones(landmarks, config)
    posture = np.empty(10)
    a, b = bones[0, 2:]
    posture[0] = np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)
    posture[1] = np.arcsin(np.clip(bones[1, 1, 1] / lengths[1, 1], -1, 1))

    # 长指只在掌系 XZ 平面屈伸。用两段的相对角避免指尖转过 -Z 时跳变。
    proximal = bones[1:, 1]
    distal = bones[1:, 2] + bones[1:, 3]
    x, z = proximal[:, 0], proximal[:, 2]
    u, w = distal[:, 0], distal[:, 2]
    if np.any(np.minimum(np.hypot(x, z), np.hypot(u, w)) < config.min_flexion_projection_m):
        raise HandTargetRejected("degenerate finger in the flexion plane")
    posture[2::2] = np.arctan2(x, z)
    posture[3::2] = np.arctan2(z * u - x * w, x * u + z * w)
    vectors = bones.sum(axis=1)
    directions = bones[:, -1] / lengths[:, -1, None]
    return HandShape(vectors, posture, directions, lengths[0].sum(), tip_gaps(vectors))
