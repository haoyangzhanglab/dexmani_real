"""把人手形状映射为 XHand 的腕尖向量、末节方向、关节姿态和对捏强度。"""

from dataclasses import dataclass

import numpy as np

from dexmani_real.configs.control.retargeting import PinchConfig
from dexmani_real.kinematics.forward import XHandKinematics
from dexmani_real.kinematics.robot_model import HAND_DOF
from dexmani_real.retargeting.landmarks import HandShape, tip_gaps

# 长指指尖指向拇指的参考轴。+X 朝掌面，-Z 朝腕部。
OPPOSITION = np.array([1.0, 0.0, -1.0]) / np.sqrt(2)


@dataclass(frozen=True, slots=True)
class HandTargets:
    """XHand 求解目标，角度和位置已按本机连杆与操作范围换算。"""

    vectors: np.ndarray
    posture: np.ndarray
    directions: np.ndarray
    pinch: np.ndarray  # 食指至小指分别与拇指对捏的强度


class RelativeAnchor:
    """相对接管的固定零点，由同一帧人手和机器人实测抓握算出。"""

    def __init__(self, model: "XHandGeometry", hand: HandShape, qpos: np.ndarray):
        fk = model.fk
        tips, directions, _ = fk.fingertip_poses(qpos)
        self.hand = hand
        self.posture = qpos[2:].copy()
        self.thumb = tips[0]
        self.thumb_origin = hand.thumb_vector(model.thumb_length)
        axes = zip(hand.directions, directions, strict=True)
        self.alignment = np.array([fk.pin.Quaternion.FromTwoVectors(a, b).matrix() for a, b in axes])
        self.gaps = tip_gaps(tips)
        self.gap_gain = np.minimum(1.0, self.gaps / np.maximum(hand.gaps, model.pinch.min_m))
        self.pinch_axes = (tips[0] - tips[1:]) / self.gaps[:, None]


class XHandGeometry:
    """由本机 URDF 和操作限位确定五指几何，按拇指到小指排列。"""

    def __init__(self, fk: XHandKinematics, limits: np.ndarray, *, pinch: PinchConfig, pinch_enabled: bool):
        self.fk = fk
        self.posture_lower, self.posture_upper = limits[2:].T
        self.pinch = pinch
        self.pinch_enabled = pinch_enabled
        ids = (*fk.joint_frame_ids, fk.fingertip_frame_ids[0])
        zero = fk.forward(np.zeros(HAND_DOF), ids)[:, :3, 3]
        joints, thumb_tip = zero[:-1], zero[-1]
        thumb = np.vstack((np.zeros(3), joints[:3], thumb_tip))
        self.thumb_length = np.linalg.norm(np.diff(thumb, axis=0), axis=1).sum()
        # 用长指两节成直角时的根尖弦长，给对捏中心留出掌前空间。
        roots, hinges = joints[4::2], joints[5::2]
        proximal = np.linalg.norm(hinges - roots, axis=1)
        self.pinch_min_x = roots[:, 0] + np.hypot(proximal, fk.distal_lengths[1:])

    def targets(self, hand: HandShape, anchor: RelativeAnchor | None) -> HandTargets:
        directions = hand.directions
        thumb = hand.thumb_vector(self.thumb_length)
        # 前两轴只影响拇指，由腕尖向量单独指定拇指目标。
        qpos = np.zeros(HAND_DOF)
        posture = qpos[2:]
        if anchor is None:
            posture[:] = hand.posture
            posture[1] = max(0.0, posture[1])
        else:
            # 先取人手增量，再限制机器人关节。提前裁剪会丢失从过伸位置开始的屈曲。
            posture[:] = anchor.posture + (hand.posture - anchor.hand.posture)
            directions = np.einsum("ijk,ik->ij", anchor.alignment, directions)
            thumb = anchor.thumb + (thumb - anchor.thumb_origin)
        np.clip(posture, self.posture_lower, self.posture_upper, out=posture)
        target = self.fk.fingertips(qpos)
        target[0] = thumb
        weights = self._oppose(target, hand, posture[3], anchor) if self.pinch_enabled else np.zeros(4)
        return HandTargets(target, posture, directions, weights)

    def _oppose(
        self, target: np.ndarray, hand: HandShape, index_flexion: float, anchor: RelativeAnchor | None
    ) -> np.ndarray:
        """先定开度和方向，再用同一个拇指目标协调四根长指。"""
        pinch = self.pinch
        separation = hand.vectors[0] - hand.vectors[1:]
        gaps = hand.gaps
        if anchor is None:
            distance = np.maximum(gaps, pinch.min_m)
        else:
            # 相对开合从实测间距起算。实测已小于最小目标时，接管不强行撑开。
            distance = anchor.gaps + anchor.gap_gain * (gaps - anchor.hand.gaps)
            distance = np.maximum(distance, np.minimum(anchor.gaps, pinch.min_m))

        # 机器人已捏紧时，人手较大的起始开度不应使对捏提前解耦。横向掠过仍减弱吸合。
        effective = np.maximum(np.minimum(gaps, distance), pinch.lateral_scale * np.abs(separation[:, 1]))
        transition = pinch.release_m - pinch.full_m
        strength = smoothstep((pinch.release_m - effective) / transition)
        weights = strength * np.exp(-np.square((effective - effective.min()) / pinch.softness_m))
        if not weights.any():
            return weights

        axis = _pinch_axes(separation, gaps, index_flexion, pinch)
        if anchor is not None:
            # 接管时保持实测轴，张开的手指建立新对捏时再转向人手轴。方向混合不改变开度。
            closing = smoothstep((anchor.gaps - np.maximum(distance, pinch.full_m)) / transition)
            axis = anchor.pinch_axes + closing[:, None] * (axis - anchor.pinch_axes)
        offset = axis * (distance / np.linalg.norm(axis, axis=1))[:, None]
        contact = (target[0] + target[1:] - offset) / 2
        if anchor is None:
            contact[:, 0] = np.maximum(contact[:, 0], self.pinch_min_x)
            contact[:, 1] = target[1:, 1]
        target[0] += (weights @ (contact + offset - target[0])) / max(1.0, weights.sum())
        blend = weights * (2 - weights)
        target[1:] += blend[:, None] * (target[0] - offset - target[1:])
        return weights


def smoothstep(value: np.ndarray) -> np.ndarray:
    t = np.clip(value, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _pinch_axes(separation: np.ndarray, gaps: np.ndarray, index_flexion: float, pinch: PinchConfig) -> np.ndarray:
    """保留人手三维对捏方向，同时避免拇指目标穿到长指背面。"""
    axis = separation / np.maximum(gaps, pinch.min_m)[:, None]
    # 食指向内弯曲时，允许拇指从没有邻指的 +Y 侧靠近。食指伸直时仍优先掌前对捏。
    approach = np.tile(OPPOSITION, (len(gaps), 1))
    approach[0, 1] = np.sin(index_flexion) * np.tanh(max(separation[0, 1], 0) / pinch.index_side_scale_m)
    approach[0] /= np.linalg.norm(approach[0])
    projection = np.einsum("ij,ij->i", axis, approach)
    axis += np.maximum(pinch.min_opposition_projection - projection, 0)[:, None] * approach
    # 近接触时两点之差容易被跟踪噪声主导，平滑退回参考轴，重合点也有确定方向。
    confidence = smoothstep((gaps - pinch.min_m) / (pinch.direction_full_m - pinch.min_m))
    return OPPOSITION + confidence[:, None] * (axis - OPPOSITION)
