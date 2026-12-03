import json
import sys
import time
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from dexmani_real.config.sensor import VRConfig
from dexmani_real.sensor.vr import VRSample, iter_vr_events
from dexmani_real.sensor.vr_diagnostics import VRStreamDiagnostics
from scripts import check_quest_stream as preflight


def make_hand():
    points = np.zeros((21, 3), dtype=np.float64)
    bases = np.array(
        [
            [-0.035, 0.035, 0.010],
            [0.035, 0.035, 0.010],
            [0.015, 0.010, 0.045],
            [-0.010, -0.020, 0.040],
            [-0.035, -0.045, 0.025],
        ]
    )
    lengths = np.tile(np.array([0.030, 0.024, 0.018]), (5, 1))
    from dexmani_real.teleop.retargeting.landmarks import FINGER_CHAINS

    for finger, chain in enumerate(FINGER_CHAINS):
        points[chain[0]] = bases[finger]
        for segment in range(1, 4):
            direction = np.array([0.0, 0.05 * (finger - 2), 1.0])
            direction /= np.linalg.norm(direction)
            points[chain[segment]] = (
                points[chain[segment - 1]] + lengths[finger, segment - 1] * direction
            )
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


@pytest.mark.parametrize("host", ["", " ", None, 123, "localhost ", "a b", "a\0b"])
def test_vr_config_rejects_invalid_host(host):
    with pytest.raises(ValueError, match="host"):
        VRConfig(host=host).validate()


@pytest.mark.parametrize("age", [0, -1, np.nan, np.inf, True, "500", 10**400])
def test_stream_diagnostics_rejects_invalid_age(age):
    with pytest.raises(ValueError, match="max_age_s"):
        VRStreamDiagnostics(max_age_s=age)


def test_stream_diagnostics_counts_updates_gaps_and_skew():
    diag = VRStreamDiagnostics(max_age_s=0.5)
    assert observe(
        diag,
        wrist_seq=1,
        hand_seq=1,
        wrist_ts=1_000_000_000,
        hand_ts=1_005_000_000,
        now_ns=1_020_000_000,
    )
    assert observe(
        diag,
        wrist_seq=2,
        hand_seq=1,
        wrist_ts=1_020_000_000,
        hand_ts=1_005_000_000,
        now_ns=1_030_000_000,
    )
    assert observe(
        diag,
        wrist_seq=4,
        hand_seq=3,
        wrist_ts=1_060_000_000,
        hand_ts=1_065_000_000,
        now_ns=1_080_000_000,
    )
    summary = diag.summary()
    assert summary["frames"] == 3
    assert summary["wrist_updates"] == 3
    assert summary["landmark_updates"] == 2
    assert summary["wrist_sequence_gaps"] == 1
    assert summary["landmark_sequence_gaps"] == 1
    assert summary["wrist_landmark_skew_ms"]["p50"] == pytest.approx(5.0)


def test_duplicate_component_sequence_does_not_create_interarrival_sample():
    diag = VRStreamDiagnostics()
    assert observe(
        diag,
        wrist_seq=1,
        hand_seq=1,
        wrist_ts=1_000_000_000,
        hand_ts=1_000_000_000,
        now_ns=1_010_000_000,
    )
    assert observe(
        diag,
        wrist_seq=1,
        hand_seq=2,
        wrist_ts=1_000_000_000,
        hand_ts=1_020_000_000,
        now_ns=1_030_000_000,
    )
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
        diag,
        wrist_seq=1,
        hand_seq=1,
        wrist_ts=1_000_000_000,
        hand_ts=1_000_000_000,
        now_ns=1_010_000_000,
        points=bad,
    )
    assert diag.invalid_frames == 1
    assert diag.wrist_updates == 0
    assert observe(
        diag,
        wrist_seq=1,
        hand_seq=1,
        wrist_ts=1_000_000_000,
        hand_ts=1_000_000_000,
        now_ns=1_010_000_000,
    )


def test_sequence_timestamp_regression_is_rejected_without_state_change():
    diag = VRStreamDiagnostics()
    assert observe(
        diag,
        wrist_seq=2,
        hand_seq=2,
        wrist_ts=1_000_000_000,
        hand_ts=1_000_000_000,
        now_ns=1_010_000_000,
    )
    assert not observe(
        diag,
        wrist_seq=3,
        hand_seq=3,
        wrist_ts=999_000_000,
        hand_ts=1_020_000_000,
        now_ns=1_030_000_000,
    )
    assert diag.wrist_updates == 1
    assert diag.landmark_updates == 1
    assert "timestamp moved backwards" in diag.last_error


def test_stale_frames_are_reported_not_silently_dropped():
    diag = VRStreamDiagnostics(max_age_s=0.05)
    assert observe(
        diag,
        wrist_seq=1,
        hand_seq=1,
        wrist_ts=1_000_000_000,
        hand_ts=1_000_000_000,
        now_ns=1_100_000_000,
    )
    assert diag.frames == 1
    assert diag.stale_frames == 1


def test_future_receive_timestamp_is_rejected():
    diag = VRStreamDiagnostics()
    assert not observe(
        diag,
        wrist_seq=1,
        hand_seq=1,
        wrist_ts=2_000_000_000,
        hand_ts=2_000_000_000,
        now_ns=1_000_000_000,
    )
    assert diag.invalid_frames == 1


def test_invalid_pose_quaternion_is_rejected():
    diag = VRStreamDiagnostics()
    assert not diag.observe(
        wrist_pos=np.zeros(3),
        wrist_quat_wxyz=np.zeros(4),
        landmarks=make_hand(),
        wrist_recv_ts_ns=1_000_000_000,
        landmarks_recv_ts_ns=1_000_000_000,
        wrist_sequence_id=1,
        landmarks_sequence_id=1,
        now_ns=1_010_000_000,
    )
    assert diag.frames == 0
    assert diag.invalid_frames == 1


def test_disconnect_resets_sequence_history_but_keeps_aggregate_metrics():
    diag = VRStreamDiagnostics()
    assert observe(
        diag,
        wrist_seq=9,
        hand_seq=9,
        wrist_ts=1_000_000_000,
        hand_ts=1_000_000_000,
        now_ns=1_010_000_000,
    )
    diag.disconnects += 1
    diag.reset_stream(disconnected_ns=1_500_000_000)
    assert not observe(
        diag,
        wrist_seq=1,
        hand_seq=1,
        wrist_ts=1_200_000_000,
        hand_ts=2_000_000_000,
        now_ns=2_010_000_000,
    )
    assert observe(
        diag,
        wrist_seq=1,
        hand_seq=1,
        wrist_ts=2_000_000_000,
        hand_ts=2_000_000_000,
        now_ns=2_010_000_000,
    )
    assert diag.frames == 2
    assert diag.disconnects == 1
    assert diag.summary()["wrist_interarrival_ms"] is None
    assert diag.summary()["landmark_interarrival_ms"] is None
    assert diag.wrist_sequence_gaps == diag.landmark_sequence_gaps == 0


@pytest.mark.parametrize(
    ("wrist_seq", "hand_seq", "wrist_ts", "hand_ts"),
    [
        (1, 3, 20, 30),
        (3, 1, 30, 20),  # one component regresses
        (2, 3, 21, 30),
        (3, 2, 30, 21),  # same sequence with a changed timestamp
        (True, 3, 20, 30),
        (3, 2.5, 30, 20),
        (0, 3, 20, 30),
    ],
)
def test_sequence_rejects_entire_pair_atomically(
    wrist_seq, hand_seq, wrist_ts, hand_ts
):
    diag = VRStreamDiagnostics()
    assert observe(diag, wrist_seq=2, hand_seq=2, wrist_ts=20, hand_ts=20, now_ns=30)
    assert not observe(
        diag,
        wrist_seq=wrist_seq,
        hand_seq=hand_seq,
        wrist_ts=wrist_ts,
        hand_ts=hand_ts,
        now_ns=40,
    )
    # Both new components arrive in the same host read as their predecessors.
    assert observe(diag, wrist_seq=3, hand_seq=3, wrist_ts=20, hand_ts=20, now_ns=40)
    summary = diag.summary()
    assert summary["wrist_updates"] == summary["landmark_updates"] == 2
    assert summary["wrist_sequence_gaps"] == summary["landmark_sequence_gaps"] == 0
    assert (
        summary["wrist_interarrival_ms"]["max"]
        == summary["landmark_interarrival_ms"]["max"]
        == 0
    )


@pytest.mark.parametrize(
    ("wrist_ts", "hand_ts", "now"),
    [
        (11, 10, 10),
        (10, 11, 10),
        (10, 10, 0),
        (True, 10, 10),
        (10, 0, 10),
        (-1, 10, 10),
        (10, 9.9, 10),
        (10, 10, np.inf),
        (10, 10, 10**400),
    ],
)
def test_timestamp_invalid_input_keeps_strict_json(wrist_ts, hand_ts, now):
    diag = VRStreamDiagnostics()
    assert not observe(
        diag, wrist_seq=1, hand_seq=1, wrist_ts=wrist_ts, hand_ts=hand_ts, now_ns=now
    )
    summary = json.loads(json.dumps(diag.summary(), allow_nan=False))
    assert summary["invalid_frames"] == 1
    assert summary["receive_age_ms"] is None


def test_timestamp_irregular_spacing_age_boundary_and_clock_regression():
    diag = VRStreamDiagnostics(max_age_s=0.5)
    for index, stamp in enumerate([1, 1, 20_000_001, 4_020_000_001], 1):
        assert observe(
            diag,
            wrist_seq=index,
            hand_seq=index,
            wrist_ts=np.uint64(stamp),
            hand_ts=stamp + 30_000_000,
            now_ns=stamp + 500_000_000,
        )
    assert not observe(
        diag,
        wrist_seq=5,
        hand_seq=5,
        wrist_ts=4_030_000_001,
        hand_ts=4_050_000_001,
        now_ns=4_500_000_000,
    )
    summary = json.loads(json.dumps(diag.summary(), allow_nan=False))
    assert summary["stale_frames"] == summary["frames"] == 4
    assert summary["wrist_interarrival_ms"]["p50"] == 20
    assert summary["wrist_interarrival_ms"]["max"] == 4000
    assert summary["wrist_landmark_skew_ms"]["max"] == 30
    assert summary["receive_age_ms"]["max"] == 500


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("landmarks", np.zeros((20, 3))),
        ("landmarks", np.full((21, 3), np.nan)),
        ("landmarks", np.full((21, 3), np.inf)),
        ("landmarks", np.ones((21, 3), complex)),
        ("wrist_pos", [0, 0]),
        ("wrist_pos", [0, np.nan, 0]),
        ("wrist_pos", [0, 0, -np.inf]),
        ("wrist_quat_wxyz", [1, 0, 0]),
        ("wrist_quat_wxyz", [2, 0, 0, 0]),
        ("wrist_quat_wxyz", [1e308, 0, 0, 0]),
        ("wrist_quat_wxyz", [1, np.nan, 0, 0]),
    ],
)
def test_diagnostic_rejects_bad_geometry_without_modifying_input(field, bad_value):
    diag = VRStreamDiagnostics()
    points = make_hand()
    original = points.copy()
    valid = {
        "wrist_pos": np.zeros(3),
        "wrist_quat_wxyz": [0.707, 0, 0.707, 0],
        "landmarks": points,
        "wrist_sequence_id": 1,
        "landmarks_sequence_id": 1,
        "wrist_recv_ts_ns": 1,
        "landmarks_recv_ts_ns": 1,
        "now_ns": 1,
    }
    assert not diag.observe(**{**valid, field: bad_value})
    assert diag.observe(**valid)
    np.testing.assert_array_equal(points, original)
    summary = json.loads(json.dumps(diag.summary(), allow_nan=False))
    assert summary["invalid_frames"] == summary["frames"] == 1
    assert summary["last_error"]


@pytest.fixture
def mock_sdk(monkeypatch):
    # CLI behavior is testable even on systems without the external HTS checkout.
    sdk = ModuleType("hand_tracking_sdk")
    sdk.TransportDisconnectedError = type(
        "TransportDisconnectedError", (Exception,), {}
    )
    sdk.unity_left_to_flu_position = lambda x, y, z: (z, -x, y)
    sdk.unity_left_to_flu_rotation = Mock(return_value=(0, 0, 0, 1))
    monkeypatch.setitem(sys.modules, "hand_tracking_sdk", sdk)
    return sdk


def paired_sample():
    stamp = time.monotonic_ns()
    pose = SimpleNamespace(x=0.1, y=0.2, z=0.3, qw=1, qx=0, qy=0, qz=0)
    return VRSample(pose, stamp, 1, SimpleNamespace(points=make_hand()), stamp, 1)


def test_preflight_config_interrupt_and_reconnect(
    mock_sdk, monkeypatch, tmp_path, capsys
):
    for device in ("xarm", "xhand_controller", "serial", "dexmani_real.robot.system"):
        monkeypatch.setitem(sys.modules, device, None)
    config = tmp_path / "experiment.py"
    config.write_text(
        "from dexmani_real.config.real import RealConfig, VRConfig\n"
        "CONFIG = RealConfig(vr=VRConfig('tcp_client', 'example.test', 8100))\n"
    )
    closed = []

    def events(config, *, source, status, running):
        assert config == VRConfig("tcp_client", "example.test", 8101)
        assert source == "hand" and running()
        try:
            status.lines_received = 5
            yield paired_sample()
            yield mock_sdk.TransportDisconnectedError("peer closed")
            yield None
            yield paired_sample()
            raise KeyboardInterrupt
        finally:
            closed.append(True)

    monkeypatch.setattr(preflight, "iter_vr_events", events)
    output = tmp_path / "reports" / "run.json"
    code = preflight.main(
        ["--config", str(config), "--port", "8101", "--output", str(output)]
    )
    assert closed and code == 0
    summary = json.loads(output.read_text())
    assert json.loads(capsys.readouterr().out) == summary
    assert summary["interrupted"] and summary["receiver"]["lines_received"] == 5
    diag = summary["diagnostics"]
    assert diag["frames"] == diag["wrist_updates"] == 2
    assert diag["wrist_interarrival_ms"] is None and diag["disconnects"] == 1


@pytest.mark.parametrize(
    "scenario",
    [
        "empty",
        "disconnected",
        "wrist_only",
        "stale",
        "bad_quat",
        "bad_timestamp",
        "interrupt",
    ],
)
def test_preflight_without_fresh_pair(mock_sdk, monkeypatch, capsys, scenario):
    def events(*args, **kwargs):
        sample = paired_sample()
        if scenario == "interrupt":
            raise KeyboardInterrupt
        if scenario == "disconnected":
            yield mock_sdk.TransportDisconnectedError("connection lost")
        elif scenario == "stale":
            yield replace(
                sample, pose_recv_ts_ns=sample.pose_recv_ts_ns - 1_000_000_000
            )
        elif scenario == "wrist_only":
            yield replace(sample, landmarks=None)
        elif scenario == "bad_quat":
            sample.pose.qw = 2
            yield sample
        elif scenario == "bad_timestamp":
            yield replace(sample, pose_recv_ts_ns=True)

    monkeypatch.setattr(preflight, "iter_vr_events", events)
    assert preflight.main([]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["interrupted"] == (scenario == "interrupt")
    diag = summary["diagnostics"]
    assert diag["stale_frames"] == diag["frames"] == int(scenario == "stale")
    assert diag["disconnects"] == int(scenario == "disconnected")
    assert diag["invalid_frames"] == int(
        scenario in ("wrist_only", "bad_quat", "bad_timestamp")
    )


def test_preflight_missing_sdk(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "hand_tracking_sdk", None)
    assert preflight.main([]) == 2
    assert "hand_tracking_sdk is unavailable" in capsys.readouterr().err


@pytest.mark.parametrize("already_exists", [True, False])
def test_preflight_never_overwrites_output(
    mock_sdk, monkeypatch, tmp_path, already_exists
):
    output = tmp_path / "report.json"

    def events(*args, **kwargs):
        assert not already_exists, (
            "existing output must be detected before opening the receiver"
        )
        output.write_text("other run")
        yield paired_sample()

    if already_exists:
        output.write_text("other run")
    monkeypatch.setattr(preflight, "iter_vr_events", events)
    with pytest.raises(SystemExit) as stop:
        preflight.main(["--output", str(output)])
    assert stop.value.code == 2
    assert output.read_text() == "other run"


def test_preflight_deadline_closes_blocked_read(mock_sdk, monkeypatch, capsys):
    closed = []

    def events(*args, **kwargs):
        try:
            time.sleep(1)
            pytest.fail("the deadline did not interrupt the SDK read")
            yield
        finally:
            closed.append(True)

    monkeypatch.setattr(preflight, "iter_vr_events", events)
    assert preflight.main(["--duration", "0.05"]) == 1
    assert closed and json.loads(capsys.readouterr().out)["diagnostics"]["frames"] == 0


def test_preflight_connection_error_reports_partial_json(mock_sdk, monkeypatch, capsys):
    def events(*args, **kwargs):
        raise ConnectionRefusedError("connection refused")
        yield

    monkeypatch.setattr(preflight, "iter_vr_events", events)
    assert preflight.main([]) == 2
    assert (
        json.loads(capsys.readouterr().out)["receiver"]["error"] == "connection refused"
    )


@pytest.mark.parametrize("mode", ["udp", "tcp_server", "tcp_client"])
def test_sdk_transport_assembly_and_connection_history(mode, monkeypatch):
    """Use the installed fork's parser, assembler and exceptions with a virtual line receiver."""
    from contextlib import closing

    from dexmani_real.sensor.vr import VRReceiveStatus

    sdk = pytest.importorskip("hand_tracking_sdk")
    assert {item.value for item in sdk.TransportMode} == {
        "udp",
        "tcp_server",
        "tcp_client",
    }
    receiver = MagicMock()
    receiver_class = {
        "udp": "UDPLineReceiver",
        "tcp_server": "TCPServerLineReceiver",
        "tcp_client": "TCPClientLineReceiver",
    }[mode]
    factory = Mock(return_value=receiver)
    monkeypatch.setattr(sdk, receiver_class, factory)
    wrist = "Right wrist:, 1,2,3,0,0.707,0,0.707"
    points = "Right landmarks:, " + ",".join(map(str, make_hand().ravel()))
    timeout = sdk.TransportTimeoutError("idle")
    disconnect = sdk.TransportDisconnectedError("peer closed")
    items = [
        (1, points.replace("Right", "Left")),
        (1, "Head pose:, 1,2,3,0,0,0,1"),
        (1, "malformed"),
        (2, wrist),
        (2, timeout),
        (3, points),
        (3, wrist),
        (3, points),
    ]
    if mode != "udp":
        items += [(4, disconnect), (5, points), (5, timeout), (6, wrist)]
    reads = iter(items)

    def recv():
        receiver.last_recv_ts_ns, item = next(reads)
        if isinstance(item, Exception):
            raise item
        return item

    receiver.recv_line.side_effect = recv
    status = VRReceiveStatus()
    with closing(
        iter_vr_events(
            VRConfig(mode, "127.0.0.1", 8765),
            source="hand",
            running=lambda: True,
            status=status,
        )
    ) as events:
        observed = [next(events) for _ in items]
    assert observed[:5] == [None] * 5
    samples = [
        (
            s.wrist_sequence_id,
            s.landmarks_sequence_id,
            s.pose_recv_ts_ns,
            s.landmarks_recv_ts_ns,
        )
        for s in observed
        if isinstance(s, VRSample)
    ]
    assert samples[:3] == [(1, 1, 2, 3), (2, 1, 3, 3), (2, 2, 3, 3)]
    if mode != "udp":
        assert observed[8:11] == [
            disconnect,
            None,
            None,
        ]  # no old wrist with the new landmarks
        assert samples[3:] == [
            (3, 3, 6, 5)
        ]  # project counters continue across reconnect
    if mode == "tcp_client":
        receiver.close.assert_called_once()
        receiver.open.assert_called_once()
    (config,) = factory.call_args.args
    assert (config.host, config.port) == ("127.0.0.1", 8765)
    assert status.parse_errors == 1 and status.lines_received == (
        7 if mode == "udp" else 9
    )


def test_hts_protocol_to_ipc_preserves_basis_order_and_receive_age(monkeypatch):
    import multiprocessing

    from dexmani_real.ipc.sensors import SensorChannels
    from dexmani_real.sensor.vr import run_vr
    from dexmani_real.teleop.retargeting.landmarks import prepare_landmarks

    sdk = pytest.importorskip("hand_tracking_sdk")
    channels = SensorChannels(multiprocessing.get_context(), vr=True)
    receiver = MagicMock()
    monkeypatch.setattr(sdk, "UDPLineReceiver", Mock(return_value=receiver))
    points = make_hand()
    reads = iter(
        [
            (10, "Right wrist:, 1,2,3,0,0.707,0,0.707"),
            (12, "Right landmarks:, " + ",".join(map(str, points.ravel()))),
        ]
    )

    def recv():
        item = next(reads, None)
        if item is None:
            channels.is_running.value = False
            raise sdk.TransportTimeoutError("finished")
        receiver.last_recv_ts_ns, line = item
        return line

    receiver.recv_line.side_effect = recv
    run_vr(channels, VRConfig(transport="udp"), hand_enabled=True)
    frame, sequence = channels.vr_ring.read()
    assert sequence == 1
    assert frame["wrist_sequence_id"] == frame["landmarks_sequence_id"] == 1
    assert frame["recv_ts_ns"] == frame["wrist_recv_ts_ns"] == 10
    assert frame["landmarks_recv_ts_ns"] == 12 and frame["connection_epoch"] == 0
    np.testing.assert_array_equal(frame["wrist_pos"], [3, -1, 2])
    np.testing.assert_allclose(
        frame["wrist_quat_wxyz"], np.array([1, 0, 0, -1]) / np.sqrt(2)
    )
    flu = points[:, [2, 0, 1]] * [1, -1, 1]
    np.testing.assert_allclose(frame["landmarks"], flu)
    palm = prepare_landmarks(frame["landmarks"])
    np.testing.assert_allclose(palm[0], 0)
    np.testing.assert_allclose(palm[9, :2], 0, atol=1e-15)
    assert palm[9, 2] > 0 and palm[5, 1] > palm[17, 1]
