"""从 HTS 右手 21 点提取手形，在 XHand 掌系中构造五条腕尖向量。"""

import numpy as np

from dexmani_real.geometry.robot_model import HandTargetRejected

FINGERS = np.arange(1, 21).reshape(5, 4)
PARENTS = FINGERS - 1
PARENTS[:, 0] = 0
TIP_INDICES = FINGERS[:, -1]
PINCH_FULL_M = 0.05
PINCH_RELEASE_M = 0.08
PINCH_MIN_M = 0.008
PINCH_FLEXION_RAD = np.deg2rad(60.0)
PINCH_SOFTNESS_M = 0.003
# 掌系中从对指指尖指向拇指的方向。+X 朝掌面，-Z 朝腕部。
OPPOSITION = np.array([1.0, 0.0, -1.0]) / np.sqrt(2)


def palm_vectors(landmarks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """五指原始腕尖向量 (m) 和按各自运动链长度归一化的向量。"""
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise HandTargetRejected("right-hand landmarks must be finite with shape (21, 3)")
    bones = points[FINGERS] - points[PARENTS]
    lengths = np.linalg.norm(bones, axis=2)
    if not ((lengths >= 0.002) & (lengths <= 0.18)).all():
        raise HandTargetRejected("hand bone lengths must be between 2 and 180 mm")

    # HTS 已给出局部关键点。中指根方向对应掌系 +Z，小指根指向食指根对应 +Y。
    forward = bones[2, 0] / lengths[2, 0]
    side = points[5] - points[17]
    side -= np.dot(side, forward) * forward
    span = np.linalg.norm(side)
    if span < 0.01:
        raise HandTargetRejected("degenerate palm: projected MCP span is below 10 mm")
    side /= span
    basis = np.column_stack((np.cross(side, forward), side, forward))
    tips = (points[TIP_INDICES] - points[0]) @ basis
    # 拇指从腕根起算，其他四指从 MCP 屈伸轴起算。
    fingers = tips.copy()
    fingers[1:] -= (points[FINGERS[1:, 0]] - points[0]) @ basis
    lengths[1:, 0] = 0
    return tips, fingers / lengths.sum(axis=1, keepdims=True)


class XHandGeometry:
    """本机掌系中的五指几何，按拇指到小指排列。"""

    def __init__(self, joints: np.ndarray, tips: np.ndarray, limits: np.ndarray):
        # 零位四指伸直，拇指从腕根经过三根转轴到指尖。
        self.roots = np.vstack((np.zeros(3), joints[4::2]))
        self.lengths = np.linalg.norm(tips - self.roots, axis=1, keepdims=True)
        thumb = np.vstack((self.roots[0], joints[:3], tips[0]))
        self.lengths[0] = np.linalg.norm(np.diff(thumb, axis=0), axis=1).sum()

        # 从长指两节长度和参考屈曲角估计对捏时的前伸量。
        hinge = joints[5::2]
        a = np.linalg.norm(hinge - self.roots[1:], axis=1)
        b = np.linalg.norm(tips[1:] - hinge, axis=1)
        flexion = np.clip(PINCH_FLEXION_RAD, *limits[5::2].T)
        self.pinch_reach = np.sqrt(a * a + b * b + 2 * a * b * np.cos(flexion))
        self.index_axis_z = joints[3, 2]
        self.index_slope = np.tan(limits[3, 1])

    def vectors(self, landmarks: np.ndarray) -> np.ndarray:
        """从 HTS 21 点构造五条米制腕尖目标，供固定版 VECTOR 求解。"""
        human, fingers = palm_vectors(landmarks)
        # 中、无名、小指没有外展轴。转入屈伸平面时保留根尖弦长，避免把侧向展开解释成弯曲。
        planar = fingers[2:]
        angle = np.arctan2(planar[:, 0], planar[:, 2])
        planar[:] = np.linalg.norm(planar, axis=1, keepdims=True) * np.column_stack(
            (np.sin(angle), np.zeros(3), np.cos(angle))
        )
        target = self.roots + self.lengths * fingers

        # 外展轴沿 -X。食指尖低于转轴时，继续追逐 +Y 位移会使指根向中指内收。
        y = self.roots[1, 1]
        span = max(0.0, target[1, 2] - self.index_axis_z) * self.index_slope
        target[1, 1] = np.clip(target[1, 1], y, y + span)

        gaps = np.linalg.norm(human[0] - human[1:], axis=1)
        nearest = gaps.min()
        if nearest >= PINCH_RELEASE_M:
            return target

        # 长指保持稳定的前伸量，拇指跟随开度。两指中点最高到长指指根。
        offset = np.maximum(gaps[:, None], PINCH_MIN_M) * OPPOSITION
        contact = target[1:].copy()
        contact[:, 0] = self.roots[1:, 0] + self.pinch_reach
        center_z = (target[0, 2] + target[1:, 2]) / 2
        contact[:, 2] = np.minimum(center_z, self.roots[1:, 2]) - offset[:, 2] / 2

        # 多指同时靠近时，只有共用的拇指需要归一化权重。每根长指按自身距离参与。
        t = min(1.0, (PINCH_RELEASE_M - nearest) / (PINCH_RELEASE_M - PINCH_FULL_M))
        strength = t * t * (3 - 2 * t)
        weights = np.exp((nearest - gaps) / PINCH_SOFTNESS_M)
        target[0] += (strength / weights.sum()) * (weights @ (contact + offset - target[0]))
        target[1:] += (strength * weights)[:, None] * (contact - target[1:])
        return target
