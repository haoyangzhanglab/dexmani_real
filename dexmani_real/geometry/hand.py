"""HTS 右手的 21 点拓扑、掌坐标系和骨长测量。"""

import numpy as np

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
