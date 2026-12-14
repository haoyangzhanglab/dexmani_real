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


@dataclass
class VRReceiveStatus:
    lines_received: int = 0
    parse_errors: int = 0
    transport_message: str | None = None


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
        if self.landmarks is None:
            return self.pose_recv_ts_ns
        return min(self.pose_recv_ts_ns, self.landmarks_recv_ts_ns)

    def to_flu(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        from hand_tracking_sdk import unity_left_to_flu_position

        # SDK 解析时已限定浮点数个数，仍需排除文本中的 NaN、Inf。
        pose = self.pose
        position = np.array(unity_left_to_flu_position(pose.x, pose.y, pose.z))
        if not np.isfinite(position).all():
            raise ValueError("non-finite VR position")
        landmarks = None
        if self.landmarks is not None:
            landmarks = np.array([unity_left_to_flu_position(*point) for point in self.landmarks.points])
            if not np.isfinite(landmarks).all():
                raise ValueError("non-finite VR landmarks")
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


def _receive_packets(receiver, client_config, running, status: VRReceiveStatus):
    """一次读操作产生一个包、断连通知或空事件，重连前先让控制端撤销旧连接。"""
    import hand_tracking_sdk as hts

    reconnect = False
    while running():
        if reconnect:
            time.sleep(client_config.reconnect_delay_s)
            if not running():
                return
            try:
                receiver.open()
                reconnect = False
            except OSError as exc:
                if not _connection_lost(exc):
                    raise
                status.transport_message = str(exc)
                yield None
            continue  # open 也可能阻塞，下一次读取前先检查退出。
        try:
            line = receiver.recv_line()
        except UnicodeDecodeError:
            line = ""  # 与其他无法解析的行统一计数。
        except hts.TransportTimeoutError as exc:
            status.transport_message = str(exc)
            yield None
            continue
        except (hts.TransportDisconnectedError, OSError) as exc:
            if isinstance(exc, OSError) and (client_config is None or not _connection_lost(exc)):
                raise
            status.transport_message = str(exc)
            yield exc if isinstance(exc, hts.TransportDisconnectedError) else hts.TransportDisconnectedError(str(exc))
            if client_config is not None:
                receiver.close()
                reconnect = True
            continue
        if not running():
            return
        status.lines_received += 1
        status.transport_message = None
        try:
            packet = hts.parse_line(line)
        except hts.ParseError:
            status.parse_errors += 1
            packet = None
        yield packet


def iter_vr_events(
    config: VRConfig,
    *,
    source: Literal["hand", "wrist", "head"],
    running: Callable[[], bool],
    status: VRReceiveStatus | None = None,
) -> Generator[VRSample | hts.TransportDisconnectedError | None, None, None]:
    """逐行返回采样、断开或 None，保留 SDK 的接收时刻。"""
    import hand_tracking_sdk as hts

    client_config = None
    address = config.host, config.port
    receiver: hts.UDPLineReceiver | hts.TCPServerLineReceiver | hts.TCPClientLineReceiver
    mode = hts.TransportMode(config.transport)
    if mode == hts.TransportMode.UDP:
        receiver = hts.UDPLineReceiver(hts.UDPReceiverConfig(*address, timeout_s=1.0))
    elif mode == hts.TransportMode.TCP_SERVER:
        receiver = hts.TCPServerLineReceiver(hts.TCPServerConfig(*address, accept_timeout_s=1.0, read_timeout_s=1.0))
    else:
        client_config = hts.TCPClientConfig(*address, connect_timeout_s=1.0, read_timeout_s=1.0)
        receiver = hts.TCPClientLineReceiver(client_config)
    if not running():
        return

    wrist = landmarks = None
    wrist_id = landmarks_id = wrist_ns = landmarks_ns = 0
    with receiver:
        logger.info("VR receiver opened: %s %s:%d", mode.value, *address)
        for packet in _receive_packets(receiver, client_config, running, status or VRReceiveStatus()):
            if isinstance(packet, hts.TransportDisconnectedError):
                wrist = landmarks = None
                wrist_ns = landmarks_ns = 0
                yield packet
                continue
            if packet is None:
                yield None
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
