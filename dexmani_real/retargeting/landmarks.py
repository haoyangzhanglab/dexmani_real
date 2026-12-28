from functools import cached_property
import numpy as np
from dexmani_real.configs.real import LandmarkConfig
from dexmani_real.kinematics.robot_model import HandTargetRejected
from dexmani_real.utils import reject_if

# 每指从手腕 0 开始，按指根到指尖排列四个关键点。
FINGER_CHAINS = np.column_stack((np.zeros(5, dtype=int), np.arange(1, 21).reshape(5, 4)))

class HandShape:
    """每帧校验掌系几何。仅接管窗口需要比较关节角和末节朝向。"""

    def __init__(self, points: np.ndarray, config: LandmarkConfig):
        bones = np.diff(points[FINGER_CHAINS], axis=1)
        lengths = np.linalg.norm(bones, axis=2)
        if not ((lengths >= config.min_bone_m) & (lengths <= config.max_bone_m)).all():
            raise HandTargetRejected(f"hand bone lengths must be finite and in [{config.min_bone_m}, {config.max_bone_m}] m")

        # 在掌系中比较手形，避免把手腕整体转动误判为手指运动。
        palm_z = bones[2, 0] / lengths[2, 0]  # 腕到中指根
        palm_y = points[5] - points[17]  # 小指根到食指根
        palm_y -= np.dot(palm_y, palm_z) * palm_z
        span = np.linalg.norm(palm_y)
        reject_if(span < config.min_palm_span_m, "degenerate palm", HandTargetRejected)
        palm_y /= span

        bones = bones @ np.column_stack((np.cross(palm_y, palm_z), palm_y, palm_z))
        # 每指四段相加得到腕到指尖的向量，重定向只需这五个掌系向量。
        self.vectors, self.bones, self.lengths = bones.sum(axis=1), bones, lengths

        self.proximal, self.distal = bones[1:, 1], bones[1:, 2] + bones[1:, 3]
        x, _, z = np.vstack((self.proximal, self.distal)).T
        reject_if(np.hypot(x, z).min() < config.min_flexion_projection_m, "degenerate flexion plane", HandTargetRejected)

    @cached_property
    def posture(self):
        thumb_proximal, thumb_distal = self.bones[0, 2:]
        angles = np.empty(10)
        angles[0] = np.arctan2(
            np.linalg.norm(np.cross(thumb_proximal, thumb_distal)),
            thumb_proximal @ thumb_distal,
        )
        angles[1] = np.arcsin(np.clip(self.proximal[0, 1] / self.lengths[1, 1], -1, 1))

        # 长指在掌系 XZ 平面屈伸。直接计算相对角，避免指尖转过 -Z 时跳变。
        x1, _, z1 = self.proximal.T
        x2, _, z2 = self.distal.T
        angles[2::2] = np.arctan2(x1, z1)
        angles[3::2] = np.arctan2(z1 * x2 - x1 * z2, x1 * x2 + z1 * z2)
        return angles

    @cached_property
    def directions(self):
        return self.bones[:, -1] / self.lengths[:, -1, None]
