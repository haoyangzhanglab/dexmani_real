import numpy as np
import pytest

from dexmani_real.config.sensor import VRConfig
from dexmani_real.sensor.vr_diagnostics import VRStreamDiagnostics


def make_hand():
    points = np.zeros((21, 3), dtype=np.float64)
    bases = np.array([
        [-0.035, 0.035, 0.010],
        [0.035, 0.035, 0.010],
        [0.015, 0.010, 0.045],
        [-0.010, -0.020, 0.040],
        [-0.035, -0.045, 0.025],
    ])
    lengths = np.tile(np.array([0.030, 0.024, 0.018]), (5, 1))
    from dexmani_real.teleop.retargeting.landmarks import FINGER_CHAINS
    for finger, chain in enumerate(FINGER_CHAINS):
        points[chain[0]] = bases[finger]
        for segment in range(1, 4):
            direction = np.array([0.0, 0.05 * (finger - 2), 1.0])
            direction /= np.linalg.norm(direction)
            points[chain[segment]] = points[chain[segment - 1]] + lengths[finger, segment - 1] * direction
    return points


def observe(diag, *, wrist_seq, hand_seq, wrist_ts, hand_ts, now_ns, points=None):
    return diag.observe(
        wrist_pos=np.zeros(3),
        wrist_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        landmarks=make_hand() if points is None else points,
        wrist_recv_ts_ns=wrist_ts,
        landmarks_recv_ts_ns=hand_ts,
        wrist_sequence_id=wrist_seq,
        landmarks_sequence_id=hand_seq,
        now_ns=now_ns,
    )


@pytest.mark.parametrize("transport", ["udp", "tcp_server", "tcp_client"])
def test_vr_config_accepts_supported_transports(transport):
    VRConfig(transport=transport).validate()


@pytest.mark.parametrize("transport", ["", "tcp", "TCP_SERVER", "unknown", None, []])
def test_vr_config_rejects_unknown_transport(transport):
    with pytest.raises(ValueError, match="transport"):
        VRConfig(transport=transport).validate()


@pytest.mark.parametrize("port", [0, 65536, True, 8000.0, "8000"])
def test_vr_config_rejects_invalid_port(port):
    with pytest.raises(ValueError, match="port"):
        VRConfig(port=port).validate()


@pytest.mark.parametrize("host", ["", " ", None, 123])
def test_vr_config_rejects_invalid_host(host):
    with pytest.raises(ValueError, match="host"):
        VRConfig(host=host).validate()


@pytest.mark.parametrize("age", [0, -1, np.nan, np.inf, True, "500"])
def test_stream_diagnostics_rejects_invalid_age(age):
    with pytest.raises(ValueError, match="max_age_s"):
        VRStreamDiagnostics(max_age_s=age)


def test_stream_diagnostics_counts_updates_gaps_and_skew():
    diag = VRStreamDiagnostics(max_age_s=0.5)
    assert observe(diag, wrist_seq=1, hand_seq=1, wrist_ts=1_000_000_000, hand_ts=1_005_000_000, now_ns=1_020_000_000)
    assert observe(diag, wrist_seq=2, hand_seq=1, wrist_ts=1_020_000_000, hand_ts=1_005_000_000, now_ns=1_030_000_000)
    assert observe(diag, wrist_seq=4, hand_seq=3, wrist_ts=1_060_000_000, hand_ts=1_065_000_000, now_ns=1_080_000_000)
    summary = diag.summary()
    assert summary["frames"] == 3
    assert summary["wrist_updates"] == 3
    assert summary["landmark_updates"] == 2
    assert summary["wrist_sequence_gaps"] == 1
    assert summary["landmark_sequence_gaps"] == 1
    assert summary["wrist_landmark_skew_ms"]["p50"] == pytest.approx(5.0)


def test_duplicate_component_sequence_does_not_create_interarrival_sample():
    diag = VRStreamDiagnostics()
    assert observe(diag, wrist_seq=1, hand_seq=1, wrist_ts=1_000_000_000, hand_ts=1_000_000_000, now_ns=1_010_000_000)
    assert observe(diag, wrist_seq=1, hand_seq=2, wrist_ts=1_000_000_000, hand_ts=1_020_000_000, now_ns=1_030_000_000)
    summary = diag.summary()
    assert summary["wrist_updates"] == 1
    assert summary["landmark_updates"] == 2
    assert summary["wrist_interarrival_ms"] is None
    assert summary["landmark_interarrival_ms"]["p50"] == pytest.approx(20.0)


def test_invalid_geometry_does_not_advance_sequence_state():
    diag = VRStreamDiagnostics()
    bad = make_hand()
    bad[4] = bad[3]
    assert not observe(
        diag, wrist_seq=1, hand_seq=1,
        wrist_ts=1_000_000_000, hand_ts=1_000_000_000,
        now_ns=1_010_000_000, points=bad,
    )
    assert diag.invalid_frames == 1
    assert diag.wrist_updates == 0
    assert observe(diag, wrist_seq=1, hand_seq=1, wrist_ts=1_000_000_000, hand_ts=1_000_000_000, now_ns=1_010_000_000)


def test_sequence_timestamp_regression_is_rejected_without_state_change():
    diag = VRStreamDiagnostics()
    assert observe(diag, wrist_seq=2, hand_seq=2, wrist_ts=1_000_000_000, hand_ts=1_000_000_000, now_ns=1_010_000_000)
    assert not observe(
        diag, wrist_seq=3, hand_seq=3,
        wrist_ts=999_000_000, hand_ts=1_020_000_000,
        now_ns=1_030_000_000,
    )
    assert diag.wrist_updates == 1
    assert diag.landmark_updates == 1
    assert "timestamp moved backwards" in diag.last_error


def test_stale_frames_are_reported_not_silently_dropped():
    diag = VRStreamDiagnostics(max_age_s=0.05)
    assert observe(diag, wrist_seq=1, hand_seq=1, wrist_ts=1_000_000_000, hand_ts=1_000_000_000, now_ns=1_100_000_000)
    assert diag.frames == 1
    assert diag.stale_frames == 1


def test_future_receive_timestamp_is_rejected():
    diag = VRStreamDiagnostics()
    assert not observe(
        diag, wrist_seq=1, hand_seq=1,
        wrist_ts=2_000_000_000, hand_ts=2_000_000_000,
        now_ns=1_000_000_000,
    )
    assert diag.invalid_frames == 1


def test_invalid_pose_quaternion_is_rejected():
    diag = VRStreamDiagnostics()
    assert not diag.observe(
        wrist_pos=np.zeros(3), wrist_quat_wxyz=np.zeros(4), landmarks=make_hand(),
        wrist_recv_ts_ns=1_000_000_000, landmarks_recv_ts_ns=1_000_000_000,
        wrist_sequence_id=1, landmarks_sequence_id=1, now_ns=1_010_000_000,
    )
    assert diag.frames == 0
    assert diag.invalid_frames == 1


def test_disconnect_resets_sequence_history_but_keeps_aggregate_metrics():
    diag = VRStreamDiagnostics()
    assert observe(diag, wrist_seq=9, hand_seq=9, wrist_ts=1_000_000_000, hand_ts=1_000_000_000, now_ns=1_010_000_000)
    diag.disconnects += 1
    diag.reset_stream()
    assert observe(diag, wrist_seq=1, hand_seq=1, wrist_ts=2_000_000_000, hand_ts=2_000_000_000, now_ns=2_010_000_000)
    assert diag.frames == 2
    assert diag.disconnects == 1
