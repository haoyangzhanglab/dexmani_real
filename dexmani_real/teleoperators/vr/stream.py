"""管理 HTS 传输、重连和共享内存发布。"""

from __future__ import annotations

import errno
import logging
import socket
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.geometry.pose import normalize_quat_wxyz
from dexmani_real.utils.log import configure_logging

if TYPE_CHECKING:
    import hand_tracking_sdk as hts

    from dexmani_real.configs.real import VRConfig


logger = logging.getLogger(__name__)
VRSource = Literal["hand", "wrist", "head"]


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
            if not isinstance(packet, hts.HeadPosePacket) or packet.side != hts.HandSide.HEAD:
                yield None
                continue
            head = _pose_to_flu(packet.data)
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


def _connection_lost(error: OSError) -> bool:
    return isinstance(error, (ConnectionError, TimeoutError)) or error.errno in (
        errno.ENETDOWN,
        errno.ENETUNREACH,
        errno.EHOSTDOWN,
        errno.EHOSTUNREACH,
        socket.EAI_AGAIN,
    )


def run_vr(shared, config: VRConfig, *, hand_enabled: bool) -> None:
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
            shared.vr.write(
                wrist_pos=event.position,
                wrist_quat_wxyz=event.quat_wxyz,
                landmarks=empty_landmarks if event.landmarks is None else event.landmarks,
                recv_ts_ns=event.recv_ts_ns,
                wrist_recv_ts_ns=event.pose_recv_ts_ns,
                landmarks_recv_ts_ns=event.landmarks_recv_ts_ns,
                wrist_sequence_id=event.wrist_sequence_id,
                landmarks_sequence_id=event.landmarks_sequence_id,
                connection_epoch=shared.vr_connection_epoch.value,
            )
    logger.info("VR receiver exited")


def _receiver(config: VRConfig):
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
            yield None
        else:
            yield packet, receiver.last_recv_ts_ns


def iter_vr_events(config, *, source, running: Callable[[], bool]):
    """逐行返回采样、断开或 None，保留 SDK 的接收时刻。"""
    receiver, reconnect_delay_s = _receiver(config)
    if not running():
        return

    with receiver:
        logger.info("VR receiver opened: %s %s:%d", config.transport, config.host, config.port)
        yield from preprocess_packets(_receive_packets(receiver, reconnect_delay_s, running), source=source)
