"""HTS 右手的 21 点拓扑、掌坐标系和骨长测量。"""

import numpy as np

BONE_CHILDREN = np.arange(1, 21)
BONE_PARENTS = BONE_CHILDREN - 1
BONE_PARENTS[::4] = 0
FINGER_CHAINS = BONE_CHILDREN.reshape(5, 4)


class HandGeometryRejected(ValueError):
    """当前输入无法定义可用的手部几何。"""


def prepare_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """将米制右手输入转换到 XHand 对齐的掌系。"""
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise HandGeometryRejected("right-hand landmarks must be finite with shape (21, 3)")
    lengths = np.linalg.norm(points[BONE_CHILDREN] - points[BONE_PARENTS], axis=1)
    if np.any(lengths < 0.002) or np.any(lengths > 0.18):
        raise HandGeometryRejected("hand bone lengths must be between 2 and 180 mm")
    centered = points - points[0]
    forward = centered[9]
    side = centered[5] - centered[17]
    forward = forward / np.linalg.norm(forward)
    side = side - np.dot(side, forward) * forward
    span = np.linalg.norm(side)
    if span < 0.01:
        raise HandGeometryRejected("degenerate palm: projected MCP span is below 10 mm")
    side /= span
    # 由有序解剖标记确定法向，不用 SVD 的任意符号，也不引入反射矩阵。
    normal = np.cross(side, forward)
    return centered @ np.column_stack((normal, side, forward))


def hand_lengths(points: np.ndarray) -> np.ndarray:
    """三个真实指骨长度及掌宽；不使用随屈曲变化的 MCP→TIP 直线距离。"""
    lengths = np.linalg.norm(np.diff(points[FINGER_CHAINS], axis=1), axis=2)
    return np.r_[lengths.ravel(), np.linalg.norm(points[5] - points[17])]
