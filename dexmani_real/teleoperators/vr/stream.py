from contextlib import closing
from dataclasses import dataclass
from typing import Literal

import numpy as np

from dexmani_real.geometry.pose import normalize_quat_wxyz
from dexmani_real.utils import configure_logging, logger, require

VRSource = Literal["hand", "wrist", "head"]


@dataclass(frozen=True)
class VRSample:
    """FLU 系下的头部或右腕位姿，联合跟踪时附带同一坐标系的关键点。"""

    wrist_pos: np.ndarray
    wrist_quat_wxyz: np.ndarray
    wrist_recv_ts_ns: int
    wrist_sequence_id: int = 0
    landmarks: np.ndarray | None = None
    landmarks_recv_ts_ns: int = 0
    landmarks_sequence_id: int = 0

    @property
    def recv_ts_ns(self) -> int:
        return (
            self.wrist_recv_ts_ns if self.landmarks is None else min(self.wrist_recv_ts_ns, self.landmarks_recv_ts_ns)
        )


def _pose_to_flu(pose) -> tuple[np.ndarray, np.ndarray] | None:
    from hand_tracking_sdk import unity_left_to_flu_position, unity_left_to_flu_rotation

    position = np.array(unity_left_to_flu_position(pose.x, pose.y, pose.z))
    try:
        require(np.isfinite(position).all(), "non-finite VR position")
        # SDK 基变换会把零四元数变成单位姿态，必须先检查原始输入。
        qw, qx, qy, qz = normalize_quat_wxyz((pose.qw, pose.qx, pose.qy, pose.qz))
    except ValueError as exc:
        logger.warning("Invalid VR pose rejected: %s", exc)
        return None
    x, y, z, w = unity_left_to_flu_rotation(qx, qy, qz, qw)
    return position, np.array([w, x, y, z])


def preprocess_packets(packets, *, source: VRSource):
    import hand_tracking_sdk as hts

    basis = np.asarray(hts.BASIS_UNITY_LEFT_TO_FLU).T
    wrist = landmarks = None
    wrist_id = landmarks_id = wrist_ns = landmarks_ns = 0
    for event in packets:
        if event is None:
            yield None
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


def run_vr(shared, config, *, hand_enabled: bool) -> None:
    configure_logging()
    source: Literal["hand", "wrist"] = "hand" if hand_enabled else "wrist"
    empty_landmarks = np.zeros((21, 3))
    with closing(iter_vr_events(config, source=source, running=lambda: shared.is_running.value)) as events:
        for event in events:
            if event is None:
                continue
            sample = vars(event).copy()
            if event.landmarks is None:
                sample["landmarks"] = empty_landmarks
            shared.vr.write(**sample, recv_ts_ns=event.recv_ts_ns)


def _receiver(config):
    import hand_tracking_sdk as hts

    address = config.host, config.port
    mode = hts.TransportMode(config.transport)
    if mode == hts.TransportMode.UDP:
        return hts.UDPLineReceiver(hts.UDPReceiverConfig(*address, timeout_s=1.0))
    if mode == hts.TransportMode.TCP_SERVER:
        server = hts.TCPServerConfig(*address, accept_timeout_s=1.0, read_timeout_s=1.0)
        return hts.TCPServerLineReceiver(server)
    client = hts.TCPClientConfig(*address, connect_timeout_s=1.0, read_timeout_s=1.0)
    return hts.TCPClientLineReceiver(client)


def iter_vr_events(config, *, source: VRSource, running):
    import hand_tracking_sdk as hts

    def packets(receiver):
        while running():
            try:
                packet = hts.parse_line(receiver.recv_line())
            except (hts.ParseError, UnicodeDecodeError, hts.TransportTimeoutError):
                yield None
            else:
                yield packet, receiver.last_recv_ts_ns

    with _receiver(config) as receiver:
        logger.info("VR receiver opened: %s %s:%d", config.transport, config.host, config.port)
        yield from preprocess_packets(packets(receiver), source=source)
