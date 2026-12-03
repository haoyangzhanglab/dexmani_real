import json
import sys
import time
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from test_hand_filter import make_hand

from dexmani_real.config.sensor import VRConfig
from dexmani_real.sensor.vr import VRSample, iter_vr_events
from dexmani_real.sensor.vr_diagnostics import VRStreamDiagnostics
from scripts import check_quest_stream as preflight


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


@pytest.fixture
def mock_sdk(monkeypatch):
    # CLI behavior is testable even on systems without the external HTS checkout.
    sdk = ModuleType("hand_tracking_sdk")
    sdk.TransportError = type("TransportError", (Exception,), {})
    sdk.TransportDisconnectedError = type(
        "TransportDisconnectedError", (sdk.TransportError,), {}
    )
    sdk.unity_left_to_flu_position = lambda x, y, z: (z, -x, y)
    sdk.unity_left_to_flu_rotation = Mock(return_value=(0, 0, 0, 1))
    monkeypatch.setitem(sys.modules, "hand_tracking_sdk", sdk)
    return sdk


def paired_sample(wrist_id=1, hand_id=1, wrist_ns=None, hand_ns=None, *, points=None):
    if wrist_ns is None:
        wrist_ns = time.monotonic_ns()
    if hand_ns is None:
        hand_ns = wrist_ns
    if points is None:
        points, _ = make_hand()
    pose = SimpleNamespace(x=0.1, y=0.2, z=0.3, qw=1, qx=0, qy=0, qz=0)
    return VRSample(
        pose, wrist_ns, wrist_id, SimpleNamespace(points=points), hand_ns, hand_id
    )


def test_paired_updates_and_irregular_intervals(mock_sdk):
    diag = VRStreamDiagnostics(max_age_s=0.05)
    ms = 1_000_000
    # Separate updates, then a gap on each component. The first two wrists share a receive.
    for wrist_id, hand_id, wrist_ms, hand_ms, now_ms in (
        (1, 1, 10, 10, 12),
        (2, 1, 10, 10, 13),
        (2, 2, 10, 30, 60),
        (4, 4, 4010, 4020, 4030),
    ):
        sample = paired_sample(wrist_id, hand_id, wrist_ms * ms, hand_ms * ms)
        assert diag.observe(sample, now_ms * ms)
    metrics = json.loads(json.dumps(diag.summary(), allow_nan=False))
    assert metrics["frames"] == 4 and metrics["stale_frames"] == 1
    assert metrics["wrist_updates"] == metrics["landmark_updates"] == 3
    assert metrics["wrist_sequence_gaps"] == metrics["landmark_sequence_gaps"] == 1
    assert metrics["wrist_interarrival_ms"]["p50"] == 2000
    assert metrics["landmark_interarrival_ms"]["max"] == 3990
    assert (
        metrics["receive_age_ms"]["max"] == 50
        and metrics["wrist_landmark_skew_ms"]["max"] == 20
    )


@pytest.mark.parametrize(
    ("wrist_id", "hand_id", "wrist_ns", "hand_ns", "now"),
    [
        (1, 3, 20, 30, 40),
        (3, 1, 30, 20, 40),
        (2, 3, 21, 30, 40),
        (3, 2, 30, 21, 40),
        (3, 3, 19, 30, 40),
        (3, 3, 30, 19, 40),
        (3, 3, 41, 30, 40),
        (3, 3, 30, 41, 40),
        (3, 3, 20, 20, 29),
        (True, 3, 20, 30, 40),
        (3, 2.5, 30, 20, 40),
        (0, 3, 20, 30, 40),
        (3, 3, True, 30, 40),
        (3, 3, -1, 30, 40),
        (3, 3, 30, 0, 40),
        (3, 3, 30, 29.9, 40),
        (3, 3, 30, 30, 0),
        (3, 3, 30, 30, np.inf),
        (3, 3, 30, 30, 10**400),
    ],
)
def test_invalid_metadata_does_not_advance_either_component(
    mock_sdk, wrist_id, hand_id, wrist_ns, hand_ns, now
):
    diag = VRStreamDiagnostics()
    assert diag.observe(paired_sample(2, 2, 20, 20), 30)
    assert not diag.observe(paired_sample(wrist_id, hand_id, wrist_ns, hand_ns), now)
    assert diag.observe(paired_sample(3, 3, np.uint64(20), 20), 40)
    metrics = json.loads(json.dumps(diag.summary(), allow_nan=False))
    assert (
        metrics["frames"]
        == metrics["wrist_updates"]
        == metrics["landmark_updates"]
        == 2
    )
    assert metrics["invalid_frames"] == 1 and metrics["last_error"]
    assert metrics["wrist_sequence_gaps"] == metrics["landmark_sequence_gaps"] == 0
    assert (
        metrics["wrist_interarrival_ms"]["max"]
        == metrics["landmark_interarrival_ms"]["max"]
        == 0
    )


def test_freshness_uses_the_control_loops_integer_nanosecond_boundary(mock_sdk):
    diag = VRStreamDiagnostics(max_age_s=1.5e-9)
    assert diag.observe(paired_sample(1, 1, 10, 11), 11)
    assert diag.stale_frames == 1


def test_disconnect_starts_a_new_pair_without_losing_totals(mock_sdk):
    diag = VRStreamDiagnostics()
    assert diag.observe(paired_sample(9, 9, 10, 10), 12)
    diag.record_disconnect(15)
    assert not diag.observe(paired_sample(1, 1, 14, 20), 21)
    assert diag.observe(paired_sample(1, 1, 20, 20), 21)
    metrics = diag.summary()
    assert metrics["frames"] == 2 and metrics["disconnects"] == 1
    assert (
        metrics["wrist_interarrival_ms"] is metrics["landmark_interarrival_ms"] is None
    )
    assert metrics["wrist_sequence_gaps"] == metrics["landmark_sequence_gaps"] == 0


@pytest.mark.parametrize(
    "points",
    [
        np.zeros((20, 3)),
        np.zeros((21, 2)),
        np.full((21, 3), np.nan),
        np.full((21, 3), np.inf),
        np.ones((21, 3), complex),
        np.zeros((21, 3)),
    ],
)
def test_bad_landmarks_leave_input_and_baseline_intact(mock_sdk, points):
    diag = VRStreamDiagnostics()
    original = points.copy()
    assert not diag.observe(paired_sample(wrist_ns=10, points=points), 10)
    sample = paired_sample(wrist_ns=10)
    good_points = sample.landmarks.points.copy()
    assert diag.observe(sample, 10)
    np.testing.assert_array_equal(points, original)
    np.testing.assert_array_equal(sample.landmarks.points, good_points)
    assert diag.frames == diag.invalid_frames == 1
    assert diag.summary()["wrist_interarrival_ms"] is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("x", [1, 2]),
        ("x", np.nan),
        ("z", -np.inf),
        ("qw", 0),
        ("qw", np.nan),
        ("qw", 2),
        ("qx", 1e308),
        ("qx", np.complex128(1j)),
    ],
)
def test_bad_wrist_never_counts_as_a_valid_pair(mock_sdk, field, value):
    sample = paired_sample(wrist_ns=10)
    setattr(sample.pose, field, value)
    diag = VRStreamDiagnostics()
    assert not diag.observe(sample, 10)
    assert diag.invalid_frames == 1 and diag.frames == 0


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


def test_preflight_missing_sdk(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "hand_tracking_sdk", None)
    output = tmp_path / "missing.json"
    assert preflight.main(["--output", str(output)]) == 2
    captured = capsys.readouterr()
    assert "hand_tracking_sdk is unavailable" in captured.err
    summary = json.loads(output.read_text())
    assert json.loads(captured.out) == summary
    assert summary["receiver"]["error"] and summary["diagnostics"]["frames"] == 0


@pytest.mark.parametrize(
    "args", [["--port", "0"], ["--max-age-ms", "inf"], ["--max-age-ms", "0"]]
)
def test_invalid_preflight_config_fails_before_receiving(monkeypatch, args):
    receiver = Mock(
        side_effect=AssertionError("invalid configuration opened the receiver")
    )
    monkeypatch.setattr(preflight, "iter_vr_events", receiver)
    with pytest.raises(SystemExit) as stop:
        preflight.main(args)
    assert stop.value.code == 2
    receiver.assert_not_called()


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
    read_completed = Mock()

    def events(*args, **kwargs):
        try:
            time.sleep(1)
            read_completed()
            yield paired_sample()
        finally:
            closed.append(True)

    monkeypatch.setattr(preflight, "iter_vr_events", events)
    assert preflight.main(["--duration", "0.05"]) == 1
    read_completed.assert_not_called()
    assert closed and json.loads(capsys.readouterr().out)["diagnostics"]["frames"] == 0


@pytest.mark.parametrize("after_frame", [False, True])
def test_preflight_connection_error_reports_partial_json(
    mock_sdk, monkeypatch, capsys, after_frame
):
    def events(*args, **kwargs):
        if after_frame:
            yield paired_sample()
            raise mock_sdk.TransportError("stream closed")
        raise ConnectionRefusedError("connection refused")

    monkeypatch.setattr(preflight, "iter_vr_events", events)
    assert preflight.main([]) == 2
    summary = json.loads(capsys.readouterr().out)
    assert summary["receiver"]["error"] == (
        "stream closed" if after_frame else "connection refused"
    )
    assert summary["diagnostics"]["frames"] == int(after_frame)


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
    points = "Right landmarks:, " + ",".join(map(str, make_hand()[0].ravel()))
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


@pytest.mark.parametrize("hand_enabled", [False, True])
def test_hts_protocol_to_ipc_preserves_basis_order_and_receive_age(
    monkeypatch, hand_enabled
):
    import multiprocessing

    from dexmani_real.geometry.hand import prepare_landmarks
    from dexmani_real.ipc.sensors import SensorChannels
    from dexmani_real.sensor.vr import run_vr

    sdk = pytest.importorskip("hand_tracking_sdk")
    channels = SensorChannels(multiprocessing.get_context(), vr=True)
    receiver = MagicMock()
    monkeypatch.setattr(sdk, "UDPLineReceiver", Mock(return_value=receiver))
    points, _ = make_hand()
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
    run_vr(channels, VRConfig(transport="udp"), hand_enabled=hand_enabled)
    frame, sequence = channels.vr_ring.read()
    assert sequence == 1
    assert frame["wrist_sequence_id"] == 1
    assert frame["landmarks_sequence_id"] == int(hand_enabled)
    assert frame["recv_ts_ns"] == frame["wrist_recv_ts_ns"] == 10
    assert frame["landmarks_recv_ts_ns"] == (12 if hand_enabled else 0)
    assert frame["connection_epoch"] == 0
    np.testing.assert_array_equal(frame["wrist_pos"], [3, -1, 2])
    np.testing.assert_allclose(
        frame["wrist_quat_wxyz"], np.array([1, 0, 0, -1]) / np.sqrt(2)
    )
    if not hand_enabled:
        np.testing.assert_array_equal(frame["landmarks"], np.zeros((21, 3)))
        return
    flu = points[:, [2, 0, 1]] * [1, -1, 1]
    np.testing.assert_allclose(frame["landmarks"], flu)
    palm = prepare_landmarks(frame["landmarks"])
    np.testing.assert_allclose(palm[0], 0)
    np.testing.assert_allclose(palm[9, :2], 0, atol=1e-15)
    assert palm[9, 2] > 0 and palm[5, 1] > palm[17, 1]


def test_heading_receives_only_head_pose_packets(monkeypatch):
    from contextlib import closing

    sdk = pytest.importorskip("hand_tracking_sdk")
    receiver = MagicMock(last_recv_ts_ns=123)
    receiver.recv_line.side_effect = [
        f"{label}:,1,2,3,0,0,0,1" for label in ("Right pose", "Head wrist", "Head pose")
    ]
    monkeypatch.setattr(sdk, "UDPLineReceiver", Mock(return_value=receiver))
    with closing(
        iter_vr_events(VRConfig("udp"), source="head", running=lambda: True)
    ) as events:
        assert next(events) is None and next(events) is None
        sample = next(events)
        assert isinstance(sample, VRSample) and sample.recv_ts_ns == 123
        assert sample.pose.x == 1
