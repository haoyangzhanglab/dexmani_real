from contextlib import closing
from typing import Literal
import numpy as np
from dexmani_real.geometry.pose import normalize_quat_wxyz
from dexmani_real.utils import configure_logging, logger, require

VRSource = Literal["hand", "wrist", "head"]

def _pose_to_flu(pose, hts) -> tuple[np.ndarray, np.ndarray] | None:
    position = np.array(hts.unity_left_to_flu_position(pose.x, pose.y, pose.z))
    try:
        require(np.isfinite(position).all(), "non-finite VR position")
        # 零四元数经基变换可能误转为单位姿态。
        qw, qx, qy, qz = normalize_quat_wxyz((pose.qw, pose.qx, pose.qy, pose.qz))
    except ValueError as exc:
        logger.warning("Invalid VR pose rejected: %s", exc)
        return None
    x, y, z, w = hts.unity_left_to_flu_rotation(qx, qy, qz, qw)
    return position, np.array([w, x, y, z])

def preprocess_packets(packets, *, source: VRSource):
    # 无 VR 的策略部署也会导入本模块，SDK 只在处理数据流时加载。
    import hand_tracking_sdk as hts

    basis = np.asarray(hts.BASIS_UNITY_LEFT_TO_FLU).T
    wrist = None
    # 仅跟踪腕部时仍需匹配共享内存的固定手形布局。
    points = np.zeros((21, 3)) if source == "wrist" else None
    wrist_id = points_id = wrist_ns = points_ns = 0

    for packet, stamp_ns in packets:
        if source == "head":
            if not isinstance(packet, hts.HeadPosePacket) or packet.side != hts.HandSide.HEAD:
                continue
            if pose := _pose_to_flu(packet.data, hts):
                yield {"wrist_quat_wxyz": pose[1], "recv_ts_ns": stamp_ns}
            continue
        if packet.side != hts.HandSide.RIGHT:
            continue

        # 坏包也推进序号并清除旧值，避免把另一通道的新包与失效样本配对。
        if isinstance(packet, hts.WristPacket) and stamp_ns >= wrist_ns:
            wrist, wrist_ns = _pose_to_flu(packet.data, hts), stamp_ns
            wrist_id += 1
        elif source == "hand" and isinstance(packet, hts.LandmarksPacket) and stamp_ns >= points_ns:
            points_ns, points_id = stamp_ns, points_id + 1
            raw = np.asarray(packet.data.points)
            points = raw @ basis if np.isfinite(raw).all() else None
        else:
            continue

        if wrist is None or points is None:
            continue
        yield {
            "wrist_pos": wrist[0],
            "wrist_quat_wxyz": wrist[1],
            "wrist_recv_ts_ns": wrist_ns,
            "wrist_sequence_id": wrist_id,
            "landmarks": points,
            "landmarks_recv_ts_ns": points_ns,
            "landmarks_sequence_id": points_id,
            "recv_ts_ns": wrist_ns if source == "wrist" else min(wrist_ns, points_ns),
        }

def run_vr(shared, config, hand_enabled: bool) -> None:
    configure_logging()
    source: VRSource = "hand" if hand_enabled else "wrist"
    with closing(iter_vr_events(config, source=source, running=lambda: shared.is_running.value)) as events:
        for sample in events:
            shared.vr.write(**sample)

def _receiver(config, hts):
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

    with _receiver(config, hts) as receiver:
        logger.info("VR receiver opened: %s %s:%d", config.transport, config.host, config.port)
        yield from preprocess_packets(packets(receiver), source=source)
