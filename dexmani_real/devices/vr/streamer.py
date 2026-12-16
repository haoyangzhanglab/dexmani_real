"""管理 HTS 传输、重连和共享内存发布。"""

from __future__ import annotations

import errno
import logging
import socket
import time
from collections.abc import Callable, Generator
from contextlib import closing
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.configs.sensor import VRConfig
from dexmani_real.devices.vr.preprocessor import VRSample, VRSource, preprocess_packets
from dexmani_real.utils.log import configure_logging

if TYPE_CHECKING:
    import hand_tracking_sdk as hts

logger = logging.getLogger(__name__)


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
            shared.vr.write(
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
            yield None
        else:
            yield packet, receiver.last_recv_ts_ns


def iter_vr_events(
    config: VRConfig, *, source: VRSource, running: Callable[[], bool]
) -> Generator[VRSample | hts.TransportDisconnectedError | None, None, None]:
    """逐行返回采样、断开或 None，保留 SDK 的接收时刻。"""
    receiver, reconnect_delay_s = _receiver(config)
    if not running():
        return

    with receiver:
        logger.info("VR receiver opened: %s %s:%d", config.transport, config.host, config.port)
        yield from preprocess_packets(_receive_packets(receiver, reconnect_delay_s, running), source=source)
