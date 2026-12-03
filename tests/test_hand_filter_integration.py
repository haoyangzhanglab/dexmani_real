"""Drive real controller/retarget/commit paths with a mock transport and clock."""

from contextlib import nullcontext
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from test_hand_filter import make_hand

from dexmani_real.config.real import RealConfig, load_config
from dexmani_real.control.actions import ActionResult
from dexmani_real.deployment.dagger import DaggerRollout
from dexmani_real.geometry.pose import Pose
from dexmani_real.robot.commands import HandCommandUnconfirmed
from dexmani_real.robot.model import XHAND_SDK_JOINT_NAMES
from dexmani_real.teleop.loop import TeleopLoop
from dexmani_real.teleop.retargeting.landmarks import hand_lengths, prepare_landmarks
from dexmani_real.teleop.retargeting.solver import HandRetargeter
from dexmani_real.teleop.tracking import VRPoseRepeatMonitor
from dexmani_real.teleop.vr import VRController

DT = 62_500_000


@pytest.fixture
def rig():
    runtime = RealConfig()
    runtime = replace(runtime, execution=replace(runtime.execution, control_dt_s=DT / 1e9))
    config = replace(runtime.hand_retargeting, landmark_filter="one_euro")
    hand = HandRetargeter(config, runtime.hand)
    lengths = hand_lengths(prepare_landmarks(make_hand()[0]))
    hand.calibrate(np.tile(lengths, (config.calibration_samples, 1)))
    mapper = Mock()
    mapper.solver.workspace = np.array([[-1.0, 1.0]] * 3)
    mapper.solver.measured_reference.side_effect = np.copy
    mapper.solver.compute_eef_pose_base.return_value = Pose(np.zeros(3), np.array([1.0, 0, 0, 0]))
    mapper.map_eef.side_effect = lambda pose, q, ref: ActionResult(ref[0].copy(), q, eef_pose=pose)
    controller = VRController(mapper, hand, runtime.teleop, np.eye(3))
    motion = Mock()
    motion.stop_signal = Event()
    loop = TeleopLoop(
        SimpleNamespace(motion=motion),
        runtime,
        Mock(),
        control_dt_ns=DT,
        task_label="test",
        sensors=Mock(),
        controller=controller,
        recording_dir=None,
        max_duration_s=None,
        keyboard=Mock(),
        audio=Mock(),
    )
    loop.robot.send_action.side_effect = lambda *a, **kw: loop.now
    loop.sensors.channels.vr_connection_epoch.value = loop.episode_vr_epoch = 1
    loop.target_deadline_ns = loop.episode_deadline_ns = loop.last_command = loop.hold_reason = None
    loop.recording = SimpleNamespace(recorder=None, control_tick=lambda *args: nullcontext())
    loop.admit_observation = Mock(return_value=[])
    return loop


def row(loop, number, angle=0):
    loop.now = 1_000_000_000 + number * DT
    return SimpleNamespace(
        control_timestamp_ns=loop.now,
        observation_timestamp_ns=loop.now - 1_000_000,
        arm={"qpos": [np.zeros(7)]},
        hand={"qpos": [loop.runtime.hand.home_qpos_rad]},
        vr={
            "landmarks": make_hand(angle)[0],
            "sequence_id": number,
            "wrist_sequence_id": number,
            "landmarks_sequence_id": number,
            "landmarks_recv_ts_ns": loop.now - 8_000_000,
            "recv_ts_ns": loop.now - 8_000_000,
            "wrist_recv_ts_ns": loop.now - 6_000_000,
            "wrist_pos": np.zeros(3),
            "wrist_quat_wxyz": np.array([1.0, 0, 0, 0]),
            "connection_epoch": 1,
        },
    )


def tick(loop, obs):
    with patch("time.monotonic_ns", return_value=loop.now):
        loop.execute_control_step(obs)


def test_full_command_commits_and_ik_rejection_resubmits_previous(rig):
    hand = rig.controller.hand_retargeter
    obs = row(rig, 1)
    tick(rig, obs)
    committed = hand.landmark_filter.state
    assert committed.timestamp_ns == obs.vr["landmarks_recv_ts_ns"]
    previous = rig.last_command
    rig.controller.action_mapper.map_eef.side_effect = lambda *a: ActionResult(None, None, "IK rejected")
    tick(rig, row(rig, 2, 0.3))
    assert rig.robot.send_action.call_args.args[0] is previous
    assert hand.landmark_filter.state is committed
    np.testing.assert_array_equal(hand.reference[0], previous.hand_qpos)


@pytest.mark.parametrize("mode", ["unconfirmed", "expired", "reconnect"])
def test_abandoned_candidate_never_advances_reference(rig, mode):
    hand = rig.controller.hand_retargeter
    tick(rig, row(rig, 1))
    previous = hand.landmark_filter.state
    reference = hand.reference
    obs = row(rig, 2, 0.5)
    if mode == "unconfirmed":
        rig.robot.send_action.side_effect = HandCommandUnconfirmed("arm published; hand failed")
    elif mode == "expired":
        obs.control_timestamp_ns -= 300_000_000
    else:
        rig.sensors.channels.vr_connection_epoch.value = 2
    tick(rig, obs)
    assert rig.pending_termination_reason is not None
    assert hand.landmark_filter.state is previous and hand.reference is reference
    if mode != "unconfirmed":
        assert rig.robot.send_action.call_count == 1
    if mode == "reconnect":
        rig.runtime_state.motion.cleanup_stage.side_effect = lambda *a: nullcontext()
        rig.end_episode(primary_failure=RuntimeError("transport closed"))
        assert hand.landmark_filter.state is None
        rig.controller.reset(obs)
        target = rig.controller.compute_target(obs, control_ns=rig.now, on_secondary_interrupt=lambda: None)
        np.testing.assert_array_equal(target.filter_state.direction_state.derivative, 0.0)


def test_same_observation_freeze_and_wrist_jump(rig):
    obs = row(rig, 1)
    assert not rig.accept_vr_observation(obs)
    tick(rig, obs)
    hand = rig.controller.hand_retargeter
    committed = hand.landmark_filter.state
    assert not rig.accept_vr_observation(obs)
    # A new wrist observation may reuse the hand packet, through a full submission.
    next_obs = row(rig, 2)
    next_obs.vr.update(landmarks_sequence_id=1, landmarks_recv_ts_ns=obs.vr["landmarks_recv_ts_ns"])
    tick(rig, next_obs)
    assert hand.landmark_filter.state is committed
    frozen = row(rig, 12)
    frozen.vr = next_obs.vr.copy()
    assert rig.accept_vr_observation(frozen)
    assert not rig.accept_vr_observation(frozen)
    jumped = row(rig, 13)
    jumped.vr["wrist_pos"][0] = 0.8
    assert not rig.accept_vr_observation(jumped)
    assert hand.landmark_filter.state is None and rig.vr_recovery_samples == 0
    rig.vr_hold_since_ns = rig.now
    with patch("dexmani_real.teleop.loop.arm_at_standstill", return_value=True), patch(
        "dexmani_real.teleop.loop.joints_sampled_since", return_value=True
    ):
        for i in range(14, 17):
            recovered = row(rig, i, .02*i)
            recovered.vr["wrist_pos"][0] = .8
            assert rig.accept_vr_observation(recovered) == (i == 16)
    # Holds renew the lease during recovery. The new anchor starts at measured EEF.
    rig.target_deadline_ns = rig.now + DT
    tick(rig, recovered)
    state = hand.landmark_filter.state
    assert state.sequence_id == 16
    np.testing.assert_array_equal(state.direction_state.derivative, 0.)
    np.testing.assert_allclose(rig.controller.action_mapper.map_eef.call_args.args[0].p, 0.)



def test_geometry_admission_precedes_reconstruction(rig):
    hand = rig.controller.hand_retargeter
    tick(rig, row(rig, 1))
    state = hand.landmark_filter.state
    for index in (4, 5):
        obs = row(rig, 2)
        p = obs.vr["landmarks"]
        if index == 4:
            p[4] += 0.85 * (p[4] - p[3])  # individually plausible, calibrated length violated
        else:
            p[5:9] += 0.85 * (p[5] - p[17])  # preserve finger chain lengths, change palm width
        target = rig.controller.compute_target(obs, control_ns=rig.now, on_secondary_interrupt=lambda: None)
        assert target.action.arm_qpos is None
        assert "calibrated tolerance" in target.action.rejection_reason
        assert target.filter_state is None and hand.landmark_filter.state is state


def test_overlapping_proposals_commit_the_submitted_target(rig):
    first = row(rig, 1)
    rig.controller.reset(first)
    a = rig.controller.compute_target(first, control_ns=rig.now, on_secondary_interrupt=lambda: None)
    second = row(rig, 2, 0.2)
    b = rig.controller.compute_target(second, control_ns=rig.now, on_secondary_interrupt=lambda: None)
    assert a.filter_state is not b.filter_state
    rig.controller.commit(a.action, a, arm_published_ns=rig.now, submit_end_ns=rig.now)
    assert rig.controller.hand_retargeter.landmark_filter.state is a.filter_state


def test_dagger_settling_rejection_takeover_and_return(rig):
    hand = rig.controller.hand_retargeter
    d = DaggerRollout.__new__(DaggerRollout)
    d.controller, d.runtime, d.runtime_state = rig.controller, rig.runtime, rig.runtime_state
    d.robot = Mock()
    d.recording = SimpleNamespace(recorder=Mock())
    d.recording.recorder.append.return_value = None
    d.result = SimpleNamespace(termination_reason=None)
    d.scheduler = SimpleNamespace(started_ns=1, dt_ns=DT)
    d.pose_repeat = VRPoseRepeatMonitor(0.5)
    d._hold = Mock()
    d.hold_ns = 1
    d._clear_policy_context = Mock()
    d._settled_after_hold = Mock(return_value=True)
    d._require_device_feedback = d.check_motion = Mock()
    d.duration_expired = Mock(return_value=False)
    d.stop = Mock()
    d.state = "RUNNING"
    d.phase = "POLICY"
    d.sensors = rig.sensors
    d.toggle()
    assert d.phase == "TAKEOVER_PENDING"
    # _accept_sample admits a fresh independent landmarks packet for settling.
    obs = row(rig, 1)
    assert not d._accept_sample(obs)
    obs = row(rig, 2)
    assert d._accept_sample(obs)
    d._expert_target(obs)
    assert hand.landmark_filter.state.sequence_id == 2 and hand.reference is None
    assert not d._accept_sample(obs)
    bad = row(rig, 3)
    bad.vr["landmarks"][4] = np.inf
    d._expert_target(bad)
    assert d.anchor_estimate is None and hand.landmark_filter.state is None
    assert not d.robot.send_action.called
    with patch.object(d, "_valid_sources", return_value=True):
        for i in range(4, 80):
            obs = row(rig, i)
            with patch("time.monotonic_ns", return_value=rig.now):
                d._expert_target(obs)
            if d.phase == "EXPERT":
                break
    assert d.phase == "EXPERT" and d.robot.send_action.call_count == 1
    np.testing.assert_allclose(d.robot.send_action.call_args.args[0].hand_qpos, obs.hand["qpos"][0])
    assert hand.landmark_filter.state.sequence_id == i
    with patch("time.monotonic_ns", return_value=rig.now):
        d.toggle()
    assert d.phase == "RETURN_PENDING" and hand.landmark_filter.state is None


def test_legacy_python_config_and_retarget_without_packet_arguments(tmp_path):
    path = tmp_path / "legacy.py"
    path.write_text(
        "from dexmani_real.config.real import RealConfig, HandRetargetingConfig\n"
        "CONFIG = RealConfig(hand_retargeting=HandRetargetingConfig(smoothing_tau_s=.03))\n"
    )
    runtime = load_config(path)
    hand = HandRetargeter(runtime.hand_retargeting, runtime.hand)
    p = make_hand()[0]
    hand.calibrate(np.tile(hand_lengths(prepare_landmarks(p)), (25, 1)))
    hand.reset(runtime.hand.home_qpos_rad, timestamp_ns=1)
    q, reason = hand.retarget(p, timestamp_ns=DT)
    assert q.shape == (12,) and reason is None and hand.landmark_filter is None
    hand.commit(q, timestamp_ns=DT)
    assert tuple(hand.fk.model.names[1:]) == tuple(XHAND_SDK_JOINT_NAMES[i] for i in hand.fk.sdk_to_urdf)


def test_failed_optimizer_keeps_last_successful_sample(rig):
    import nlopt

    hand = rig.controller.hand_retargeter
    tick(rig, row(rig, 1))
    original = hand.landmark_filter.state
    hand.optimizer = Mock(wraps=hand.optimizer)
    hand.optimizer.optimize.side_effect = nlopt.RoundoffLimited()
    next_obs = row(rig, 2, 0.2)
    target = rig.controller.compute_target(next_obs, control_ns=rig.now, on_secondary_interrupt=lambda: None)
    assert "RoundoffLimited" in target.action.rejection_reason and target.filter_state is None
    tick(rig, next_obs)
    assert hand.landmark_filter.state is original


def test_historical_raw_and_exported_sdk_joint_order(tmp_path):
    import os
    from pathlib import Path

    import zarr

    from dexmani_real.data.export import ExportConfig, export_zarr
    from dexmani_real.data.raw import RawReader

    fixture = os.environ.get("QUEST_HAND_TEST_EPISODE")
    if not fixture:
        pytest.skip("set QUEST_HAND_TEST_EPISODE to a recorded ordinary teleop episode")
    path = Path(fixture)
    with RawReader(path) as reader:
        assert reader.data_file.mode == "r"
        assert reader["vr_landmarks"].shape == (reader.num_frames, 21, 3)
        assert (
            reader["vr_landmarks_recv_ts_ns"].dtype == reader["vr_landmarks_sequence_id"].dtype == np.uint64
        )
        action = reader["action_hand_joint_target"][:]
        measured = reader["hand_qpos"][:]
        ends = np.r_[reader.segment_starts[1:], reader.num_frames]
    store = tmp_path / "converted.zarr"
    export_zarr(path, store, processing=ExportConfig(), fields=["action", "joint_state"])
    root = zarr.open_group(str(store), mode="r")
    np.testing.assert_array_equal(root["meta/episode_ends"][:], ends)
    np.testing.assert_array_equal(root["data/action"][:, 7:], action.astype(np.float32))
    np.testing.assert_array_equal(root["data/joint_state"][:, 7:], measured.astype(np.float32))
    assert root.attrs["action_semantics"] == "held_accepted_joint_target"


def test_copied_target_only_commits_explicit_packet(rig):
    hand = rig.controller.hand_retargeter
    obs = row(rig, 1)
    hand.reset(rig.runtime.hand.home_qpos_rad, timestamp_ns=1)
    q, error, candidate = hand.propose_target(
        obs.vr["landmarks"], timestamp_ns=rig.now,
        filter_timestamp_ns=obs.vr["landmarks_recv_ts_ns"], sequence_id=1,
    )
    assert error is None
    hand.commit(q.copy(), timestamp_ns=rig.now)
    assert hand.landmark_filter.state is None
    hand.commit(q.copy(), timestamp_ns=rig.now, filter_state=candidate)
    assert hand.landmark_filter.state is candidate


@pytest.mark.parametrize("mode", ["none", "one_euro"])
def test_matching_anchor_still_requires_calibrated_palm(rig, mode):
    config = replace(rig.runtime.hand_retargeting, landmark_filter=mode)
    hand = HandRetargeter(config, rig.runtime.hand)
    obs = row(rig, 1)
    p, hand.calibration = make_hand()
    p[5:9] += 0.85 * (p[5] - p[17])
    hand.reset(rig.runtime.hand.home_qpos_rad, timestamp_ns=1)
    q, error, state = hand.propose_target(
        p, timestamp_ns=rig.now, anchor=(rig.runtime.hand.home_qpos_rad, prepare_landmarks(p)),
        filter_timestamp_ns=obs.vr["landmarks_recv_ts_ns"], sequence_id=1,
    )
    assert q is None and state is None
    assert "calibrated tolerance" in str(error)


def test_tactile_dropout_does_not_create_contact_onset():
    from scripts.benchmark.hand_filter_metrics import contact_timing

    # A force already present when feedback resumes has no observed onset.
    forces = np.array([0.0, np.nan, 1.0, 0.0, 1.0])
    stamps = np.arange(1, 6)
    ep = SimpleNamespace(
        contact=np.tile(forces[:, None], (1, 5)), dense=np.full((5, 5), np.nan),
        tactile_ns=np.array([1, 0, 3, 4, 5]), segments=lambda: [(0, 5)],
        controls=stamps, config=RealConfig().hand_retargeting,
    )
    tips = np.zeros((5, 5, 3))
    tips[:4, 1, 0] = 0.1
    result = contact_timing(ep, {"tips": tips})
    assert result["recorded_onsets"] == 1 and result["valid_timing_rows"] == 4
    assert result["matched_fk_minus_feedback_ms"] == [0.0]
    assert result["aggregate_norm_p95"] == 1.0 and result["max_taxel_norm_p95"] is None


def test_raw_replay_admits_batched_packets_and_missing_tactile(monkeypatch):
    import os
    from pathlib import Path

    from dexmani_real.data.raw import RawReader
    from scripts.benchmark.hand_filter_inputs import palm_stream, read_episode
    from scripts.benchmark.hand_filter_metrics import replay

    fixture = os.environ.get("QUEST_HAND_TEST_EPISODE")
    if not fixture:
        pytest.skip("set QUEST_HAND_TEST_EPISODE to a recorded ordinary teleop episode")
    # Emulate two decoded packets from one TCP receive, changing only in-memory rows.
    get_field = RawReader.__getitem__
    read_timing = RawReader.read_timing

    def field(reader, key):
        values = get_field(reader, key)
        if key == "vr_landmarks_recv_ts_ns":
            values = values[:]
            values[1] = values[0]
        return values

    def timing(reader, *args, **kwargs):
        rows = read_timing(reader, *args, **kwargs)
        rows["tactile_aggregate_ns"][1] = 0
        return rows

    monkeypatch.setattr(RawReader, "__getitem__", field)
    monkeypatch.setattr(RawReader, "read_timing", timing)
    ep = read_episode(Path(fixture), "validation")
    assert ep.tactile_ns[1] == 0 and ep.ids[1] > ep.ids[0]
    # Replay just the affected packets and the next independent measurement.
    ep = replace(
        ep, points=ep.points[:3], stamps=ep.stamps[:3], ids=ep.ids[:3],
        controls=ep.controls[:3], starts=np.array([0]), initial=ep.initial[:1],
    )
    from dexmani_real.teleop.retargeting.landmarks import HandGeometryRejected

    palm = palm_stream(ep)
    assert replay(ep, palm, None)["errors"] == [None, None, None]
    filtered = replay(ep, palm, (2.0, 0.2, 2.0))
    assert filtered["errors"] == [None, HandGeometryRejected, None]
    np.testing.assert_array_equal(filtered["q"][0], filtered["q"][1])
