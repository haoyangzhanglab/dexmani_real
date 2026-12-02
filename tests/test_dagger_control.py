"""Hardware-free DAgger handover regressions adapted from fd7acaf."""

import time
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import zarr

from dexmani_real.config.real import RealConfig
from dexmani_real.control.actions import ActionMapper, ActionResult
from dexmani_real.data.export import ExportConfig, export_zarr
from dexmani_real.data.raw import RawReader
from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.deployment.dagger import DaggerPolicySession, DaggerRollout
from dexmani_real.deployment.inference import PolicyWorker
from dexmani_real.deployment.rollout import HOLD_REFRESH_S
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.robot.commands import FeedbackUnavailable, HandCommandUnconfirmed
from dexmani_real.robot.system import Robot
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE, STANDSTILL_DWELL_S
from dexmani_real.robot.xhand.driver import XHand
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.observation import ObservationNeeds
from dexmani_real.runtime.state import SessionState


@pytest.fixture
def rig(monkeypatch, tmp_path):
    runtime = RealConfig()
    runtime = replace(runtime, execution=replace(runtime.execution, control_dt_s=0.05, action_steps=2))
    mapper = ActionMapper.for_mode(
        "joint", arm=runtime.arm, hand=runtime.hand, motion=runtime.motion, environment=runtime.environment,
    )
    clock = NS(now=1_000_000_000, sequence=1)
    monkeypatch.setattr(time, "monotonic_ns", lambda: clock.now)
    arm = np.zeros(1, dtype=ARM_STATE_DTYPE)
    hand = np.zeros(1, dtype=HAND_STATE_DTYPE)
    arm["qpos"] = runtime.arm.home_qpos
    hand["qpos"] = runtime.hand.home_qpos_rad
    robot = Mock(hand_feedback_pending=False, hand_config=runtime.hand)
    robot.hold_hand.return_value = True
    robot.hand = NS(crc_counts={}, tactile_reset_metadata={}, tactile_calibration_metadata={})
    robot.read_state.side_effect = lambda: NS(arm=arm.copy(), hand=hand.copy())
    robot.send_action.side_effect = lambda *a, **kw: clock.now
    channels = NS(vr_connection_epoch=NS(value=0), vr_ring=Mock(), camera_ring=Mock())
    camera = CameraSnapshot(
        None, CameraIntrinsics(16, 16, 20.0, 20.0, 8.0, 8.0, "none", (0.0,) * 5), 0.001, None
    )
    model = Mock(future=None)
    model.poll.side_effect = lambda: PolicyWorker.poll(model)
    queries = []

    def predict(rows, *, reset_episode):
        queries.append((rows, reset_episode))
        model.future = Future()

    model.predict.side_effect = predict
    # The expert target is distinguishable on every VR frame without running IK or retargeting.
    controller = Mock(config=replace(runtime.teleop, control_hz=20))
    controller.hand_retargeter.anchor_step.return_value = (hand["qpos"][0].copy(), None)

    def expert_target(row, **kwargs):
        arm_target, hand_target = row.arm["qpos"][0].copy(), row.hand["qpos"][0].copy()
        offset = row.vr["sequence_id"] * 0.0001
        arm_target[0] += offset
        hand_target[0] += offset
        return NS(action=ActionResult(arm_target, hand_target))

    controller.compute_target.side_effect = expert_target
    ep = DaggerRollout(
        SessionState(), runtime, NS(action_mode="joint", n_obs_steps=2, future_steps=5),
        episode_cancel_epoch=1, robot=robot, sensors=NS(channels=channels), action_mapper=mapper,
        observations=NS(needs=ObservationNeeds(), project=lambda row: {"stamp": row.control_timestamp_ns}),
        model=model, max_duration_s=None, index=1, output_dir=tmp_path, record_raw=True,
        effective_parameters={}, camera_snapshot=camera, controller=controller,
    )
    ep.scheduler.started_ns = clock.now
    recorder = ep.recording.recorder = Mock()
    recorder.append.return_value = None

    def sample():
        clock.now += ep.scheduler.dt_ns
        clock.sequence += 1
        stamp = clock.now
        arm["timestamp_ns"] = hand["timestamp_ns"] = stamp
        vr = {
            "wrist_pos": np.zeros(3),
            "wrist_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0]),
            "landmarks": np.zeros((21, 3)),
            "wrist_recv_ts_ns": stamp,
            "landmarks_recv_ts_ns": stamp,
            "recv_ts_ns": stamp,
            "wrist_sequence_id": clock.sequence,
            "landmarks_sequence_id": clock.sequence,
            "connection_epoch": channels.vr_connection_epoch.value,
        }
        channels.vr_ring.read.return_value = (vr, clock.sequence)
        channels.camera_ring.read.return_value = (
            {
                "rgb": np.zeros((16, 16, 3), np.uint8),
                "depth": np.zeros((16, 16), np.uint16),
                "timestamp_ns": stamp,
            },
            clock.sequence,
        )
        return vr

    def tick():
        sample()
        ep.step()

    sample()
    return NS(ep=ep, robot=robot, model=model, controller=controller, recorder=recorder,
              arm=arm, hand=hand, channels=channels, clock=clock, sample=sample, tick=tick, queries=queries)


def enter_expert(rig):
    rig.ep.toggle()
    for _ in range(50):
        rig.tick()
        if rig.ep.phase == "EXPERT":
            return
    pytest.fail("stationary feedback did not admit expert control")


def wait_for_policy_resume(rig):
    for _ in range(20):
        rig.tick()
        if rig.ep.phase == "POLICY":
            assert rig.ep.state == "RESUMING"
            return
    pytest.fail("stable arm did not resume policy")


@pytest.fixture
def hand_write(rig):
    # Exercise the Robot and XHand measured-hold path up to the synchronous SDK write.
    robot = Robot(rig.ep.runtime.arm, rig.ep.runtime.hand, motion=rig.ep.runtime_state.motion)
    robot.hand = XHand(rig.ep.runtime.hand)
    robot.hand_feedback.snapshot = lambda: rig.hand.copy()
    robot.hand.send_position = Mock(return_value=0)
    rig.robot.hold_hand.side_effect = robot.hold_hand
    return robot.hand.send_position


def test_takeover_requires_new_stationary_confirmed_feedback(rig, hand_write):
    ep = rig.ep
    rig.tick()
    assert ep.history and ep.scheduler.query is not None
    session = DaggerPolicySession(ep.runtime, "fixture.pt")
    session.episode = ep
    session.handle_command_batch(["v"])
    assert not ep.history and ep.scheduler.query is ep.scheduler.plan is None
    assert rig.robot.send_action.call_args.args[0].arm_hold
    np.testing.assert_array_equal(hand_write.call_args.args[0], rig.hand["qpos"][0])
    rig.robot.hand_feedback_pending = True
    for _ in range(5):
        rig.tick()
    assert ep.phase == "TAKEOVER_PENDING"
    rig.recorder.append.assert_not_called()
    rig.robot.hand_feedback_pending = False
    rig.arm["qvel"] = ep.runtime.arm.standstill_velocity_tolerance_rad_s + 0.001
    for _ in range(5):
        rig.tick()
    assert ep.phase == "TAKEOVER_PENDING"
    assert all(call.args[0].arm_hold for call in rig.robot.send_action.call_args_list)
    rig.recorder.append.assert_not_called()
    rig.arm["qvel"] = 0.0
    for _ in range(50):
        rig.tick()
        if ep.phase == "EXPERT":
            break
    assert ep.phase == "EXPERT"


def test_handover_holds_measured_hand_after_arm_publication(rig, hand_write):
    ep = rig.ep
    acknowledgements = []

    def confirm(target, **kwargs):
        kwargs["check_abort"]()
        assert rig.robot.send_action.call_args.args[0].arm_hold
        np.testing.assert_array_equal(target, rig.hand["qpos"][0])
        assert ep.hold_ns is None
        rig.clock.now += 3_000_000
        acknowledgements.append(rig.clock.now)
        return 0

    hand_write.side_effect = confirm
    enter_expert(rig)
    # The measured finger now differs from the last expert target.
    rig.hand["qpos"][0, 0] += 0.01
    rig.sample()
    ep.toggle()
    assert len(acknowledgements) == 2
    assert ep.hold_ns == acknowledgements[-1] > rig.hand["timestamp_ns"][0]
    assert ep.next_hold_ns == ep.hold_ns - 3_000_000 + int(HOLD_REFRESH_S * 1e9)
    assert ep.phase == "RETURN_PENDING"


@pytest.mark.parametrize("returning", [False, True])
def test_unconfirmed_hand_hold_aborts_after_arm_publication(rig, returning):
    if returning:
        enter_expert(rig)
    previous_hold = rig.ep.hold_ns
    recorded = rig.recorder.append.call_count
    rig.robot.hold_hand.return_value = False
    rig.hand["timestamp_ns"] = 0
    with pytest.raises(FeedbackUnavailable, match="hold not confirmed"):
        rig.ep.toggle()
    assert rig.robot.send_action.call_args.args[0].arm_hold
    assert rig.ep.hold_ns == previous_hold
    assert rig.recorder.append.call_count == recorded
    assert not rig.queries
    assert rig.ep.phase == ("RETURN_PENDING" if returning else "TAKEOVER_PENDING")


@pytest.mark.parametrize("loss", ["jump", "stale", "missing"])
def test_invalid_vr_holds_and_ignores_late_policy_result(rig, loss):
    rig.tick()
    late = rig.model.future
    enter_expert(rig)
    complete = rig.recorder.append.call_count
    submissions = rig.robot.send_action.call_count
    sample = rig.sample()
    if loss == "jump":
        sample["wrist_pos"][0] += 1.0
    elif loss == "stale":
        sample["recv_ts_ns"] -= 600_000_000
    else:
        rig.channels.vr_ring.read.return_value = None
    rig.ep.step()
    assert rig.ep.phase == "TAKEOVER_PENDING"
    late.set_result(np.ones((5, 19)))
    rig.tick()
    assert rig.model.future is None
    assert rig.ep.scheduler.query is rig.ep.scheduler.plan is None
    assert rig.recorder.append.call_count == complete
    assert rig.ep.phase == "TAKEOVER_PENDING"
    subsequent = rig.robot.send_action.call_args_list[submissions:]
    assert subsequent and all(call.args[0].arm_hold for call in subsequent)
    rig.recorder.mark_gap.assert_called()
    rig.ep.toggle()
    assert rig.ep.phase == "TAKEOVER_PENDING"


@pytest.mark.parametrize("device", ["arm", "hand"])
def test_return_stale_feedback_terminates_even_with_inflight_future(rig, device):
    enter_expert(rig)
    rig.ep.toggle()
    rig.model.future = Future()
    rig.sample()
    getattr(rig, device)["timestamp_ns"] = 0
    # Resume the real run loop at the active handover, including its stopping path.
    rig.ep.prepare = Mock()
    rig.robot.feedback_next_ns = rig.clock.now
    result = rig.ep.run(poll_operator=Mock(side_effect=[None, None]))
    assert result.termination_reason == "cancelled" and "stale" in result.termination_details
    rig.robot.stop.assert_called_once_with()
    assert not rig.queries


def test_return_requires_standstill_confirmation_and_post_refresh_feedback(rig):
    enter_expert(rig)
    ep = rig.ep
    ep.toggle()
    previous_hold = ep.hold_ns
    rig.arm["qvel"][0, 0] = ep.runtime.arm.standstill_velocity_tolerance_rad_s + 0.001
    rig.tick()
    assert ep.phase == "RETURN_PENDING"
    rig.arm["qvel"] = 0.0
    rig.robot.hand_feedback_pending = True
    rig.tick()
    assert ep.phase == "RETURN_PENDING"
    rig.robot.hand_feedback_pending = False
    rig.clock.now = ep.next_hold_ns
    rig.sample()
    # Both samples are fresh, but precede completion of the periodic hold.
    def confirm_hold(**kwargs):
        rig.clock.now += 1
        return True

    rig.robot.hold_hand.side_effect = confirm_hold
    rig.ep.step()
    assert ep.hold_ns > rig.hand["timestamp_ns"][0] > previous_hold
    assert ep.phase == "RETURN_PENDING"
    assert rig.robot.send_action.call_args.args[0].arm_hold
    assert not rig.queries
    # A gap interrupts the accumulated standstill evidence even if the next sample is fresh.
    for _ in range(3):
        rig.tick()
    rig.clock.now += int(ep.runtime.arm.feedback_max_age_s * 1e9)
    rig.tick()
    settled_ns = rig.clock.now + int(STANDSTILL_DWELL_S * 1e9)
    while rig.clock.now < settled_ns:
        assert ep.phase == "RETURN_PENDING" and not rig.queries
        rig.tick()
    assert ep.phase == "POLICY" and ep.state == "RESUMING"
    # A refresh in RESUMING must also fence off older feedback.
    rig.clock.now = ep.next_hold_ns
    rig.tick()
    assert len(rig.queries) == 1 and ep.scheduler.query is None
    rig.model.future.set_result(np.zeros((5, 19)))
    wait_for_policy_resume(rig)
    assert len(rig.queries) == 2 and rig.queries[-1][1]


@pytest.mark.parametrize("motion_at", ["observation", "mapping", "mapping_drift"])
def test_motion_during_resume_discards_prediction(rig, monkeypatch, motion_at):
    ep = rig.ep
    enter_expert(rig)
    ep.toggle()
    wait_for_policy_resume(rig)
    stale = rig.model.future
    assert stale is not None and rig.queries[-1][1]
    actions = np.tile(np.r_[rig.arm["qpos"][0], rig.hand["qpos"][0]], (5, 1))
    actions[:, 0] = 0.123

    def move_arm():
        if motion_at == "mapping_drift":
            rig.arm["qpos"][0, 0] += 2 * ep.runtime.arm.standstill_position_tolerance_rad
        else:
            rig.arm["qvel"][0, 0] = 2 * ep.runtime.arm.standstill_velocity_tolerance_rad_s
        # An independent SDK sample arrives after the observation used for mapping.
        rig.clock.now += 1
        rig.arm["timestamp_ns"] = rig.clock.now

    if motion_at == "observation":
        move_arm()
    else:
        map_joint = ep.action_mapper.map_joint

        def move_while_mapping(*args):
            move_arm()
            return map_joint(*args)

        monkeypatch.setattr(ep.action_mapper, "map_joint", move_while_mapping)
        stale.set_result(actions)
    rig.tick()
    assert ep.phase == "RETURN_PENDING"
    assert not ep.history and ep.scheduler.query is ep.scheduler.plan is None
    assert rig.robot.send_action.call_args.args[0].arm_hold

    if motion_at != "observation":
        monkeypatch.setattr(ep.action_mapper, "map_joint", map_joint)
    rig.arm["qvel"] = 0
    if not stale.done():
        rig.tick()
        assert ep.phase == "RETURN_PENDING"
        stale.set_result(actions)
    wait_for_policy_resume(rig)
    assert len(rig.queries) == 2
    rows, reset = rig.queries[-1]
    assert reset and all(row["stamp"] == rig.clock.now for row in rows)
    assert rig.robot.send_action.call_args.args[0].arm_hold
    actions = actions.copy()
    actions[:, 0] = 0.024
    rig.model.future.set_result(actions)
    rig.tick()
    assert ep.state == "RUNNING"
    assert rig.robot.send_action.call_args.args[0].arm_qpos[0] == 0.024


@pytest.mark.parametrize("stage", ["submission", "commit"])
def test_first_expert_failure_never_starts_freeze_monitor(rig, stage):
    ep = rig.ep
    ep.toggle()
    if stage == "submission":
        error = HandCommandUnconfirmed("no hand acknowledgement")
        rig.robot.send_action.side_effect = error
    else:
        error = RuntimeError("commit failed")
        rig.controller.commit.side_effect = error
    with pytest.raises(type(error)) as caught:
        for _ in range(50):
            rig.tick()
    assert caught.value is error
    assert not rig.robot.send_action.call_args.args[0].arm_hold
    assert ep.phase == "TAKEOVER_PENDING" and ep.pose_repeat.since_ns is None
    rig.recorder.append.assert_not_called()


def test_expired_expert_lease_ends_rollout(rig):
    enter_expert(rig)
    submissions = rig.robot.send_action.call_count
    rig.clock.now = rig.ep.expert_deadline_ns
    rig.tick()
    assert rig.ep.finished
    assert rig.ep.result.termination_details == "target_expired"
    assert rig.robot.send_action.call_count == submissions
    rig.ep.toggle()
    assert rig.ep.finished and rig.ep.result.termination_details == "target_expired"
    assert rig.robot.send_action.call_count == submissions


def test_two_interventions_export_and_resume(rig, tmp_path):
    ep = rig.ep
    rec = ep.recording.recorder = EpisodeRecorder(tmp_path, control_hz=20, hand=rig.robot.hand)
    rec.start(task_label="test", collection_source=ep.collection_source, camera_snapshot=ep.camera_snapshot,
              effective_parameters={})
    policy_action = np.tile(np.r_[rig.arm["qpos"][0], rig.hand["qpos"][0]], (5, 1))
    policy_action[:, 0] = 0.123
    try:
        ep.scheduler.mode = "async"
        rig.tick()
        rig.model.future.set_result(policy_action)
        rig.tick()
        assert ep.scheduler.plan is not None
        rig.tick()
        assert ep.scheduler.query is not None and not rig.model.future.done()
        for intervention in range(2):
            enter_expert(rig)
            assert ep.scheduler.plan is ep.scheduler.query is None
            assert not rig.robot.send_action.call_args.args[0].arm_hold
            rig.tick()
            ep.toggle()
            assert rec.pending_segment_start
            if intervention == 0:
                rig.tick()
                assert ep.phase == "RETURN_PENDING"
                rig.model.future.set_result(policy_action)
            wait_for_policy_resume(rig)
            assert ep.scheduler.plan is None
            rows, reset = rig.queries[-1]
            assert reset and all(r["stamp"] == rig.clock.now for r in rows)
            assert rig.robot.send_action.call_args.args[0].arm_hold
            rig.model.future.set_result(policy_action)
            rig.tick()
            assert ep.state == "RUNNING"
            assert rig.robot.send_action.call_args.args[0].arm_qpos[0] == 0.123
    finally:
        completion = rec.finish(save=True, reason="operator")
    assert completion.error is None
    committed = [c.args[0] for c in rig.controller.commit.call_args_list]
    assert len(committed) == 4
    expected = np.stack([np.r_[c.arm_qpos, c.hand_qpos] for c in committed])
    sent = [call.args[0] for call in rig.robot.send_action.call_args_list]
    expert = [c for c in sent if not c.arm_hold and c.arm_qpos[0] != 0.123]
    np.testing.assert_array_equal([np.r_[c.arm_qpos, c.hand_qpos] for c in expert], expected)
    assert len(np.unique(expected[:, 0])) == 4
    with RawReader(rec.published_path) as reader:
        assert reader.num_frames == 4
        assert reader.meta["collection_source"] == "dagger_intervention"
        np.testing.assert_array_equal(reader.segment_starts, [0, 2])
        np.testing.assert_array_equal(reader["action_arm_joint_target"][:], expected[:, :7])
        np.testing.assert_array_equal(reader["action_hand_joint_target"][:], expected[:, 7:])
        sequences = reader["vr_sequence_id"][:]
        assert np.all(np.diff(sequences.astype("int64")) > 0)
    out = tmp_path / "export.zarr"
    export_zarr(rec.published_path, out, processing=ExportConfig(), fields=["action"])
    root = zarr.open_group(str(out), mode="r")
    np.testing.assert_array_equal(root["data/action"][:], expected.astype("float32"))
    np.testing.assert_array_equal(root["meta/episode_ends"][:], [2, 4])
