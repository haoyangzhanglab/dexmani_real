from __future__ import annotations

import logging
import time
from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.config.sensor import VRConfig
from dexmani_real.geometry.pose import normalize_quat_wxyz, xyzw_to_wxyz
from dexmani_real.utils.log import configure_logging

if TYPE_CHECKING:
    from hand_tracking_sdk import (
        HandLandmarks,
        HeadPose,
        TransportDisconnectedError,
        WristPose,
    )

logger = logging.getLogger(__name__)


@dataclass
class VRReceiveStatus:
    lines_received: int = 0
    parse_errors: int = 0
    transport_message: str | None = None


@dataclass(frozen=True)
class VRSample:
    pose: WristPose | HeadPose
    pose_recv_ts_ns: int
    wrist_sequence_id: int = 0
    landmarks: HandLandmarks | None = None
    landmarks_recv_ts_ns: int = 0
    landmarks_sequence_id: int = 0


def _finite_vector(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite array with shape {shape}")
    return array


def _pose_to_flu(pose):
    from hand_tracking_sdk import unity_left_to_flu_position

    position = _finite_vector(unity_left_to_flu_position(pose.x, pose.y, pose.z), (3,), "position")
    return position, rotation_to_flu(pose)


def rotation_to_flu(pose):
    from hand_tracking_sdk import unity_left_to_flu_rotation

    # SDK 基变换会把零四元数变成单位姿态，必须先检查原始输入。
    qw, qx, qy, qz = normalize_quat_wxyz((pose.qw, pose.qx, pose.qy, pose.qz))
    return xyzw_to_wxyz(unity_left_to_flu_rotation(qx, qy, qz, qw))


def _landmarks_to_flu(points):
    from hand_tracking_sdk import unity_left_to_flu_position

    return _finite_vector(
        [unity_left_to_flu_position(*point) for point in points], (21, 3), "landmarks"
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
                wrist_pos, wrist_quat = _pose_to_flu(event.pose)
                landmarks = empty_landmarks if event.landmarks is None else _landmarks_to_flu(event.landmarks.points)
            except ValueError as exc:
                logger.warning("Invalid VR hand frame rejected: %s", exc)
                continue
            recv_ts_ns = event.pose_recv_ts_ns
            if event.landmarks is not None:
                recv_ts_ns = min(recv_ts_ns, event.landmarks_recv_ts_ns)
            # IPC 写入失败属于 worker 故障，不能当作坏包跳过。
            shared.vr_ring.write(
                wrist_pos=wrist_pos,
                wrist_quat_wxyz=wrist_quat,
                landmarks=landmarks,
                recv_ts_ns=recv_ts_ns,
                wrist_recv_ts_ns=event.pose_recv_ts_ns,
                landmarks_recv_ts_ns=event.landmarks_recv_ts_ns,
                wrist_sequence_id=event.wrist_sequence_id,
                landmarks_sequence_id=event.landmarks_sequence_id,
                connection_epoch=shared.vr_connection_epoch.value,
            )
    logger.info("VR receiver exited")


def iter_vr_events(
    config: VRConfig, *, source: Literal["hand", "wrist", "head"], running,
    status: VRReceiveStatus | None = None,
) -> Generator[VRSample | TransportDisconnectedError | None, None, None]:
    """每次有限读取后返回采样、断开或 None，保留数据首次接收时刻。"""
    from hand_tracking_sdk import (
        HandFrame,
        HandFrameAssembler,
        HandSide,
        HeadPosePacket,
        LandmarksPacket,
        ParseError,
        TCPClientConfig,
        TCPClientLineReceiver,
        TCPServerConfig,
        TCPServerLineReceiver,
        TransportDisconnectedError,
        TransportMode,
        TransportTimeoutError,
        UDPLineReceiver,
        UDPReceiverConfig,
        WristPacket,
        parse_line,
    )

    mode = TransportMode(config.transport)
    client_config = None
    receiver: UDPLineReceiver | TCPServerLineReceiver | TCPClientLineReceiver
    if mode == TransportMode.UDP:
        receiver = UDPLineReceiver(UDPReceiverConfig(config.host, config.port, timeout_s=1.0))
    elif mode == TransportMode.TCP_SERVER:
        receiver = TCPServerLineReceiver(
            TCPServerConfig(config.host, config.port, accept_timeout_s=1.0, read_timeout_s=1.0)
        )
    else:
        client_config = TCPClientConfig(
            config.host, config.port, connect_timeout_s=1.0, read_timeout_s=1.0
        )
        receiver = TCPClientLineReceiver(client_config)
    assembler = HandFrameAssembler(include_wall_time=False) if source == "hand" else None
    wrist_sequence_id = landmarks_sequence_id = 0
    if not running():
        return
    with receiver:
        logger.info("VR receiver opened: %s %s:%d", mode.value, config.host, config.port)
        # 使用有期限的单次读取，空闲连接也能响应退出。
        while running():
            try:
                line = receiver.recv_line()
            except UnicodeDecodeError:
                line = None
            except TransportTimeoutError as exc:
                if status is not None:
                    status.transport_message = str(exc)
                yield None
                continue
            except (TransportDisconnectedError, ConnectionError) as exc:
                if isinstance(exc, ConnectionError):
                    if client_config is None:
                        raise
                    exc = TransportDisconnectedError(str(exc))
                if status is not None:
                    status.transport_message = str(exc)
                if assembler is not None:
                    assembler.reset()
                # 先通知调用方撤销旧连接，再尝试客户端重连。
                yield exc
                if client_config is not None:
                    receiver.close()
                    while running():
                        time.sleep(client_config.reconnect_delay_s)
                        if not running():
                            break
                        try:
                            receiver.open()
                        except (ConnectionError, TimeoutError) as error:
                            if status is not None:
                                status.transport_message = str(error)
                            yield None
                        else:
                            break
                continue
            if not running():
                break
            if status is not None:
                status.lines_received += 1
                status.transport_message = None
            try:
                packet = parse_line(line) if line is not None else None
            except ParseError:
                packet = None
            if packet is None:
                if status is not None:
                    status.parse_errors += 1
                yield None
                continue
            recv_ts_ns = receiver.last_recv_ts_ns
            if source == "head":
                yield VRSample(packet.data, recv_ts_ns) if isinstance(packet, HeadPosePacket) else None
                continue
            if packet.side != HandSide.RIGHT:
                yield None
                continue
            # 同批到达的包可共享接收时刻，按实际更新的分量计数。
            if isinstance(packet, WristPacket):
                wrist_sequence_id += 1
                if assembler is None:
                    yield VRSample(packet.data, recv_ts_ns, wrist_sequence_id)
                    continue
            elif isinstance(packet, LandmarksPacket) and assembler is not None:
                landmarks_sequence_id += 1
            else:
                yield None
                continue
            frame = assembler.push_packet(packet, recv_ts_ns=recv_ts_ns)
            if isinstance(frame, HandFrame):
                yield VRSample(
                    frame.wrist, frame.wrist_recv_ts_ns, wrist_sequence_id, frame.landmarks,
                    frame.landmarks_recv_ts_ns, landmarks_sequence_id,
                )
            else:
                yield None
