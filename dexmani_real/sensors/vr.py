"""接收 HTS 原始包，分别维护腕部和手部关键点的序号与接收时间。"""

from __future__ import annotations

import errno
import logging
import socket
import time
from collections.abc import Callable, Generator
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.config.sensor import VRConfig
from dexmani_real.geometry.pose import normalize_quat_wxyz
from dexmani_real.utils.log import configure_logging

if TYPE_CHECKING:
    import hand_tracking_sdk as hts

logger = logging.getLogger(__name__)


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


def _connection_lost(error: OSError) -> bool:
    return isinstance(error, (ConnectionError, TimeoutError)) or error.errno in (
        errno.ENETDOWN,
        errno.ENETUNREACH,
        errno.EHOSTDOWN,
        errno.EHOSTUNREACH,
        socket.EAI_AGAIN,
    )


def run_vr(shared, config: VRConfig, *, hand_enabled: bool) -> None:
    """接收 HTS 右手事件并发布控制观测。"""
    configure_logging()
    from hand_tracking_sdk import TransportDisconnectedError

    source: Literal["hand", "wrist"] = "hand" if hand_enabled else "wrist"
    empty_landmarks = np.zeros((21, 3))
    with closing(iter_vr_events(config, source=source, running=lambda: shared.is_running.value)) as events:
        for event in events:
            if not shared.is_running.value:
                break
            if isinstance(event, TransportDisconnectedError):
                shared.vr_connection_epoch.value += 1
                logger.warning("VR transport disconnected: %s", event)
                continue
            if event is None:
                continue
            try:
                wrist_pos, wrist_quat, landmarks = event.to_flu()
            except ValueError as exc:
                logger.warning("Invalid VR hand frame rejected: %s", exc)
                continue
            # IPC 写入失败属于 worker 故障，不能当作坏包跳过。
            shared.vr_ring.write(
                wrist_pos=wrist_pos,
                wrist_quat_wxyz=wrist_quat,
                landmarks=empty_landmarks if landmarks is None else landmarks,
                recv_ts_ns=event.recv_ts_ns,
                wrist_recv_ts_ns=event.pose_recv_ts_ns,
                landmarks_recv_ts_ns=event.landmarks_recv_ts_ns,
                wrist_sequence_id=event.wrist_sequence_id,
                landmarks_sequence_id=event.landmarks_sequence_id,
                connection_epoch=shared.vr_connection_epoch.value,
            )
    logger.info("VR receiver exited")


def _receiver(config: VRConfig):
    """使用逐行接收器以保留断连事件和原始接收时间。"""
    import hand_tracking_sdk as hts

    address = config.host, config.port
    mode = hts.TransportMode(config.transport)
    if mode == hts.TransportMode.UDP:
        return hts.UDPLineReceiver(hts.UDPReceiverConfig(*address, timeout_s=1.0)), None
    if mode == hts.TransportMode.TCP_SERVER:
        server = hts.TCPServerConfig(*address, accept_timeout_s=1.0, read_timeout_s=1.0)
        return hts.TCPServerLineReceiver(server), None
    client = hts.TCPClientConfig(*address, connect_timeout_s=1.0, read_timeout_s=1.0)
    return hts.TCPClientLineReceiver(client), client.reconnect_delay_s


def _reconnect(receiver, delay, running):
    """只有 TCP 客户端需要重连，每次阻塞前后检查退出。"""
    while running():
        time.sleep(delay)
        if not running():
            return
        try:
            receiver.open()
            return
        except OSError as exc:
            if not _connection_lost(exc):
                raise
            yield None


def _receive_packets(receiver, reconnect_delay_s: float | None, running):
    """一次读操作产生一个包、断连通知或空事件，重连前先让控制端撤销旧连接。"""
    import hand_tracking_sdk as hts

    while running():
        try:
            line = receiver.recv_line()
        except (UnicodeDecodeError, hts.TransportTimeoutError):
            yield None
            continue
        except (hts.TransportDisconnectedError, OSError) as exc:
            if isinstance(exc, OSError) and (reconnect_delay_s is None or not _connection_lost(exc)):
                raise
            yield exc if isinstance(exc, hts.TransportDisconnectedError) else hts.TransportDisconnectedError(str(exc))
            if reconnect_delay_s is not None:
                receiver.close()
                yield from _reconnect(receiver, reconnect_delay_s, running)
            continue
        if not running():
            return
        try:
            packet = hts.parse_line(line)
        except hts.ParseError:
            packet = None
        yield packet


def iter_vr_events(
    config: VRConfig, *, source: Literal["hand", "wrist", "head"], running: Callable[[], bool]
) -> Generator[VRSample | hts.TransportDisconnectedError | None, None, None]:
    """逐行返回采样、断开或 None，保留 SDK 的接收时刻。"""
    import hand_tracking_sdk as hts

    receiver, reconnect_delay_s = _receiver(config)
    if not running():
        return

    wrist = landmarks = None
    wrist_id = landmarks_id = wrist_ns = landmarks_ns = 0
    with receiver:
        logger.info("VR receiver opened: %s %s:%d", config.transport, config.host, config.port)
        for packet in _receive_packets(receiver, reconnect_delay_s, running):
            if packet is None or isinstance(packet, hts.TransportDisconnectedError):
                if packet is not None:
                    wrist = landmarks = None
                    wrist_ns = landmarks_ns = 0
                yield packet
                continue
            stamp = receiver.last_recv_ts_ns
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
