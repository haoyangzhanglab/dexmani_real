"""按 HTS 原始来源时间组合右手观测，将 Unity 姿态转换到 FLU 坐标系。"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.geometry.pose import normalize_quat_wxyz

if TYPE_CHECKING:
    import hand_tracking_sdk as hts

VRSource = Literal["hand", "wrist", "head"]

# 组合观测的 recv_ts_ns 取腕部与关键点中较早的接收时刻。
VR_FIELDS: list[tuple] = [
    ("wrist_pos", "<f8", (3,)),
    ("wrist_quat_wxyz", "<f8", (4,)),
    ("landmarks", "<f8", (21, 3)),
    ("recv_ts_ns", "<u8"),
    ("wrist_recv_ts_ns", "<u8"),
    ("landmarks_recv_ts_ns", "<u8"),
    ("wrist_sequence_id", "<u8"),
    ("landmarks_sequence_id", "<u8"),
]
VR_DTYPE = np.dtype([*VR_FIELDS, ("connection_epoch", "<u8")], align=True)


@dataclass(frozen=True)
class VRSample:
    pose: hts.WristPose | hts.HeadPose
    pose_recv_ts_ns: int
    wrist_sequence_id: int = 0
    landmarks: hts.HandLandmarks | None = None
    landmarks_recv_ts_ns: int = 0
    landmarks_sequence_id: int = 0

    @property
    def recv_ts_ns(self) -> int:
        """较早分量决定组合观测的新鲜度。"""
        return self.pose_recv_ts_ns if self.landmarks is None else min(self.pose_recv_ts_ns, self.landmarks_recv_ts_ns)

    def to_flu(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        from hand_tracking_sdk import BASIS_UNITY_LEFT_TO_FLU, unity_left_to_flu_position

        # SDK 解析时已限定浮点数个数，仍需排除文本中的 NaN、Inf。
        pose = self.pose
        position = np.array(unity_left_to_flu_position(pose.x, pose.y, pose.z))
        if not np.isfinite(position).all():
            raise ValueError("non-finite VR position")
        landmarks = None
        if self.landmarks is not None:
            points = np.asarray(self.landmarks.points)
            if not np.isfinite(points).all():
                raise ValueError("non-finite VR landmarks")
            landmarks = points @ np.asarray(BASIS_UNITY_LEFT_TO_FLU).T
        return position, rotation_to_flu(pose), landmarks


def rotation_to_flu(pose: hts.WristPose | hts.HeadPose) -> np.ndarray:
    from hand_tracking_sdk import unity_left_to_flu_rotation

    # SDK 基变换会把零四元数变成单位姿态，必须先检查原始输入。
    qw, qx, qy, qz = normalize_quat_wxyz((pose.qw, pose.qx, pose.qy, pose.qz))
    x, y, z, w = unity_left_to_flu_rotation(qx, qy, qz, qw)
    return np.array([w, x, y, z])


def preprocess_packets(
    packets: Iterable[tuple[hts.ParsedPacket, int] | hts.TransportDisconnectedError | None], *, source: VRSource
) -> Iterator[VRSample | hts.TransportDisconnectedError | None]:
    """一包对应一个事件。断线时清空分量，序号在同一进程内继续递增。"""
    import hand_tracking_sdk as hts

    wrist = landmarks = None
    wrist_id = landmarks_id = wrist_ns = landmarks_ns = 0
    for event in packets:
        if event is None or isinstance(event, hts.TransportDisconnectedError):
            if event is not None:
                wrist = landmarks = None
                wrist_ns = landmarks_ns = 0
            yield event
            continue
        packet, stamp = event
        if source == "head":
            is_head = isinstance(packet, hts.HeadPosePacket) and packet.side == hts.HandSide.HEAD
            yield VRSample(packet.data, stamp) if is_head else None
            continue

        # 腕和关键点独立更新，同批等时包仍推进各自序号。断连后必须重新收齐分量。
        if packet.side != hts.HandSide.RIGHT:
            yield None
            continue
        if isinstance(packet, hts.WristPacket) and stamp >= wrist_ns:
            wrist, wrist_ns = packet.data, stamp
            wrist_id += 1
        elif source == "hand" and isinstance(packet, hts.LandmarksPacket) and stamp >= landmarks_ns:
            landmarks, landmarks_ns = packet.data, stamp
            landmarks_id += 1
        else:
            yield None
            continue
        if wrist is not None and (source == "wrist" or landmarks is not None):
            yield VRSample(wrist, wrist_ns, wrist_id, landmarks, landmarks_ns, landmarks_id)
        else:
            yield None
