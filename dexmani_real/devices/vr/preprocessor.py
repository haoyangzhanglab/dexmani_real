"""按 HTS 原始来源时间组合右手观测，将 Unity 姿态转换到 FLU 坐标系。"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.geometry.pose import normalize_quat_wxyz

if TYPE_CHECKING:
    import hand_tracking_sdk as hts

logger = logging.getLogger(__name__)
VRSource = Literal["hand", "wrist", "head"]

# 组合观测的 recv_ts_ns 取腕部与关键点中较早的接收时刻。
VR_DTYPE = np.dtype(
    [
        ("wrist_pos", "<f8", (3,)),
        ("wrist_quat_wxyz", "<f8", (4,)),
        ("landmarks", "<f8", (21, 3)),
        ("recv_ts_ns", "<u8"),
        ("wrist_recv_ts_ns", "<u8"),
        ("landmarks_recv_ts_ns", "<u8"),
        ("wrist_sequence_id", "<u8"),
        ("landmarks_sequence_id", "<u8"),
        ("connection_epoch", "<u8"),
    ],
    align=True,
)


@dataclass(frozen=True, slots=True)
class VRSample:
    """FLU 系下的头部或右腕位姿，联合跟踪时附带同一坐标系的关键点。"""

    position: np.ndarray
    quat_wxyz: np.ndarray
    pose_recv_ts_ns: int
    wrist_sequence_id: int = 0
    landmarks: np.ndarray | None = None
    landmarks_recv_ts_ns: int = 0
    landmarks_sequence_id: int = 0

    @property
    def recv_ts_ns(self) -> int:
        """较早分量决定组合观测的新鲜度。"""
        return self.pose_recv_ts_ns if self.landmarks is None else min(self.pose_recv_ts_ns, self.landmarks_recv_ts_ns)


def _pose_to_flu(pose: hts.WristPose | hts.HeadPose) -> tuple[np.ndarray, np.ndarray] | None:
    from hand_tracking_sdk import unity_left_to_flu_position, unity_left_to_flu_rotation

    position = np.array(unity_left_to_flu_position(pose.x, pose.y, pose.z))
    try:
        if not np.isfinite(position).all():
            raise ValueError("non-finite VR position")
        # SDK 基变换会把零四元数变成单位姿态，必须先检查原始输入。
        qw, qx, qy, qz = normalize_quat_wxyz((pose.qw, pose.qx, pose.qy, pose.qz))
    except ValueError as exc:
        logger.warning("Invalid VR pose rejected: %s", exc)
        return None
    x, y, z, w = unity_left_to_flu_rotation(qx, qy, qz, qw)
    return position, np.array([w, x, y, z])


def preprocess_packets(
    packets: Iterable[tuple[hts.ParsedPacket, int] | hts.TransportDisconnectedError | None], *, source: VRSource
) -> Iterator[VRSample | hts.TransportDisconnectedError | None]:
    """一包对应一个事件。断线时清空分量，序号在同一进程内继续递增。"""
    import hand_tracking_sdk as hts

    basis = np.asarray(hts.BASIS_UNITY_LEFT_TO_FLU).T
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
            head = _pose_to_flu(packet.data) if is_head else None
            yield VRSample(*head, stamp) if head is not None else None
            continue
        if packet.side != hts.HandSide.RIGHT:
            yield None
            continue
        # 只变换新到的分量。坏包也推进其序号和时间，禁止用旧值与下一包配对。
        if isinstance(packet, hts.WristPacket) and stamp >= wrist_ns:
            wrist, wrist_ns = _pose_to_flu(packet.data), stamp
            wrist_id += 1
        elif source == "hand" and isinstance(packet, hts.LandmarksPacket) and stamp >= landmarks_ns:
            landmarks_ns = stamp
            landmarks_id += 1
            points = np.asarray(packet.data.points)
            landmarks = points @ basis if np.isfinite(points).all() else None
        else:
            yield None
            continue
        if wrist is not None and (source == "wrist" or landmarks is not None):
            yield VRSample(*wrist, wrist_ns, wrist_id, landmarks, landmarks_ns, landmarks_id)
        else:
            yield None
