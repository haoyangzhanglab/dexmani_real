from functools import cached_property

import numpy as np

from dexmani_real.configs.real import LandmarkConfig
from dexmani_real.kinematics.robot_model import HandTargetRejected
from dexmani_real.utils import reject_if

FINGERS = np.arange(1, 21).reshape(5, 4)
PARENTS = FINGERS - 1
PARENTS[:, 0] = 0


class HandShape:
    """每帧校验掌系几何。仅接管窗口需要比较关节角和末节朝向。"""

    def __init__(self, landmarks: np.ndarray, config: LandmarkConfig):
        points = np.asarray(landmarks, dtype=np.float64)
        reject_if(points.shape != (21, 3), "right-hand landmarks must have shape (21, 3)", HandTargetRejected)
        bones = points[FINGERS] - points[PARENTS]
        lengths = np.linalg.norm(bones, axis=2)
        if not ((lengths >= config.min_bone_m) & (lengths <= config.max_bone_m)).all():
            raise HandTargetRejected(
                f"hand bone lengths must be finite and in [{config.min_bone_m}, {config.max_bone_m}] m"
            )

        # 中指根方向对应掌系 +Z，小指根指向食指根对应 +Y。
        forward, side = bones[2, 0] / lengths[2, 0], points[5] - points[17]
        side -= np.dot(side, forward) * forward
        span = np.linalg.norm(side)
        reject_if(span < config.min_palm_span_m, "degenerate palm", HandTargetRejected)
        side /= span
        basis = np.column_stack((np.cross(side, forward), side, forward))
        bones = bones @ basis
        self.vectors = bones.sum(axis=1)
        self.bones, self.lengths = bones, lengths
        self.proximal, self.distal = bones[1:, 1], bones[1:, 2] + bones[1:, 3]
        for segment in (self.proximal, self.distal):
            if np.any(np.hypot(segment[:, 0], segment[:, 2]) < config.min_flexion_projection_m):
                raise HandTargetRejected("degenerate finger in the flexion plane")

    @cached_property
    def posture(self):
        a, b = self.bones[0, 2:]
        angles = np.empty(10)
        angles[0] = np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)
        angles[1] = np.arcsin(np.clip(self.proximal[0, 1] / self.lengths[1, 1], -1, 1))
        # 长指在掌系 XZ 平面屈伸。相对角避免指尖转过 -Z 时跳变。
        x, _, z = self.proximal.T
        u, _, w = self.distal.T
        angles[2::2] = np.arctan2(x, z)
        angles[3::2] = np.arctan2(z * u - x * w, x * u + z * w)
        return angles

    @cached_property
    def directions(self):
        return self.bones[:, -1] / self.lengths[:, -1, None]
