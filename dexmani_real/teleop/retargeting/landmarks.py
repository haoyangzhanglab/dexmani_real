from functools import cached_property
import numpy as np
from dexmani_real.configs.real import LandmarkConfig
from dexmani_real.kinematics.robot_model import HandTargetRejected
from dexmani_real.utils import reject_if

# 每行从腕点 0 起，保证五指的向量都以手腕为原点。
FINGER_CHAINS = np.column_stack((np.zeros(5, dtype=int), np.arange(1, 21).reshape(5, 4)))

class HandShape:
    """掌系骨向量用于重定向，接管判稳时才计算关节角和末节方向。"""

    def __init__(self, points: np.ndarray, config: LandmarkConfig):
        bones = np.diff(points[FINGER_CHAINS], axis=1)
        lengths = np.linalg.norm(bones, axis=2)
        if not ((lengths >= config.min_bone_m) & (lengths <= config.max_bone_m)).all():
            raise HandTargetRejected(
                f"hand bone lengths must be finite and in [{config.min_bone_m}, {config.max_bone_m}] m"
            )

        # 在掌系中比较手形，避免把手腕整体转动误判为手指运动。
        palm_z = bones[2, 0] / lengths[2, 0]  # 腕到中指根
        palm_y = points[5] - points[17]  # 小指根到食指根
        palm_y -= np.dot(palm_y, palm_z) * palm_z
        span_m = np.linalg.norm(palm_y)
        reject_if(span_m < config.min_palm_span_m, "degenerate palm", HandTargetRejected)
        palm_y /= span_m

        palm_axes = np.column_stack((np.cross(palm_y, palm_z), palm_y, palm_z))
        bones = bones @ palm_axes
        self.vectors = bones.sum(axis=1)
        self.bones = bones
        self.lengths = lengths

        # 四根长指共用屈伸模型，拇指单独计算。
        self.proximal = bones[1:, 1]
        self.distal = bones[1:, 2] + bones[1:, 3]
        x, _, z = np.vstack((self.proximal, self.distal)).T
        reject_if(
            np.hypot(x, z).min() < config.min_flexion_projection_m,
            "degenerate flexion plane", HandTargetRejected,
        )

    @cached_property
    def posture(self) -> np.ndarray:
        thumb_proximal, thumb_distal = self.bones[0, 2:]
        angles_rad = np.empty(10)
        angles_rad[0] = np.arctan2(
            np.linalg.norm(np.cross(thumb_proximal, thumb_distal)),
            thumb_proximal @ thumb_distal,
        )
        angles_rad[1] = np.arcsin(np.clip(self.proximal[0, 1] / self.lengths[1, 1], -1, 1))

        # 在掌系 XZ 平面直接求相对角，避免越过 −Z 时跳变。
        x1, _, z1 = self.proximal.T
        x2, _, z2 = self.distal.T
        angles_rad[2::2] = np.arctan2(x1, z1)
        angles_rad[3::2] = np.arctan2(z1 * x2 - x1 * z2, x1 * x2 + z1 * z2)
        return angles_rad

    @cached_property
    def directions(self) -> np.ndarray:
        return self.bones[:, -1] / self.lengths[:, -1, None]
