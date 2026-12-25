from contextlib import closing
from typing import Literal
import numpy as np
from dexmani_real.geometry.pose import normalize_quat_wxyz
from dexmani_real.utils import configure_logging, logger, require

VRSource = Literal["hand", "wrist", "head"]

def _pose_to_flu(pose) -> tuple[np.ndarray, np.ndarray] | None:
    from hand_tracking_sdk import unity_left_to_flu_position, unity_left_to_flu_rotation
    position = np.array(unity_left_to_flu_position(pose.x, pose.y, pose.z))
    try:
        require(np.isfinite(position).all(), "non-finite VR position")
        qw, qx, qy, qz = normalize_quat_wxyz((pose.qw, pose.qx, pose.qy, pose.qz))  # 基变换前拒绝零四元数，避免误转为单位姿态。
    except ValueError as exc:
        logger.warning("Invalid VR pose rejected: %s", exc)
        return None
    x, y, z, w = unity_left_to_flu_rotation(qx, qy, qz, qw)
    return position, np.array([w, x, y, z])

def preprocess_packets(packets, *, source: VRSource):
    import hand_tracking_sdk as hts
    basis = np.asarray(hts.BASIS_UNITY_LEFT_TO_FLU).T
    wrist, points = None, None
    wrist_id = points_id = wrist_ns = points_ns = 0
    empty = np.zeros((21, 3))
    for packet, stamp in packets:
        if source == "head":
            if not isinstance(packet, hts.HeadPosePacket) or packet.side != hts.HandSide.HEAD:
                continue
            if pose := _pose_to_flu(packet.data):
                yield {"wrist_pos": pose[0], "wrist_quat_wxyz": pose[1], "wrist_recv_ts_ns": stamp, "recv_ts_ns": stamp}
            continue
        if packet.side != hts.HandSide.RIGHT:
            continue
        if isinstance(packet, hts.WristPacket) and stamp >= wrist_ns:  # 坏包推进序号并清除旧值，禁止跨过丢失的分量配对。
            wrist, wrist_ns = _pose_to_flu(packet.data), stamp
            wrist_id += 1
        elif source == "hand" and isinstance(packet, hts.LandmarksPacket) and stamp >= points_ns:
            points_ns, points_id = stamp, points_id + 1
            raw = np.asarray(packet.data.points)
            points = raw @ basis if np.isfinite(raw).all() else None
        else:
            continue
        if wrist is None or (source == "hand" and points is None):
            continue
        yield {
            "wrist_pos": wrist[0], "wrist_quat_wxyz": wrist[1], "wrist_recv_ts_ns": wrist_ns, "wrist_sequence_id": wrist_id,
            "landmarks": empty if points is None else points, "landmarks_recv_ts_ns": points_ns, "landmarks_sequence_id": points_id,
            "recv_ts_ns": wrist_ns if points is None else min(wrist_ns, points_ns)
        }

def run_vr(shared, config, hand_enabled: bool) -> None:
    configure_logging()
    source: VRSource = "hand" if hand_enabled else "wrist"
    with closing(iter_vr_events(config, source=source, running=lambda: shared.is_running.value)) as events:
        for sample in events:
            shared.vr.write(**sample)

def _receiver(config):
    import hand_tracking_sdk as hts
    address = config.host, config.port
    if config.transport == "udp":
        return hts.UDPLineReceiver(hts.UDPReceiverConfig(*address, timeout_s=1.0))
    if config.transport == "tcp_server":
        return hts.TCPServerLineReceiver(hts.TCPServerConfig(*address, accept_timeout_s=1.0, read_timeout_s=1.0))
    return hts.TCPClientLineReceiver(hts.TCPClientConfig(*address, connect_timeout_s=1.0, read_timeout_s=1.0))

def iter_vr_events(config, *, source: VRSource, running):
    import hand_tracking_sdk as hts

    def packets(receiver):
        while running():
            try:
                packet = hts.parse_line(receiver.recv_line())
            except (hts.ParseError, UnicodeDecodeError, hts.TransportTimeoutError):
                continue
            yield packet, receiver.last_recv_ts_ns

    with _receiver(config) as receiver:
        logger.info("VR receiver opened: %s %s:%d", config.transport, config.host, config.port)
        yield from preprocess_packets(packets(receiver), source=source)
