"""Hardware-free handover, Raw export and CLI regression tests."""

import argparse
import importlib.util
import subprocess
import sys
import time
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from dexmani_policy.datasets.demonstration import DemonstrationDataset

from dexmani_real.cli_args import duration_budget, nonnegative_int, positive_int
from dexmani_real.config.real import RealConfig
from dexmani_real.control.actions import ActionMapper
from dexmani_real.data.export import ExportConfig, export_zarr
from dexmani_real.data.raw import VR_DATASET_SPECS, RawReader
from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.deployment.dagger import DaggerPolicySession, DaggerRollout
from dexmani_real.deployment.inference import PolicyWorker
from dexmani_real.deployment.rollout import HOLD_REFRESH_S, Rollout
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.replay.trajectory import load_trajectory
from dexmani_real.robot.commands import FeedbackUnavailable, HandCommandUnconfirmed
from dexmani_real.robot.system import Robot
from dexmani_real.robot.xarm7.protocol import (
    ARM_STATE_DTYPE,
    HOME_POSITION_TOLERANCE_RAD,
    STANDSTILL_DWELL_S,
)
from dexmani_real.robot.xarm7.standstill import ArmStandstillTracker
from dexmani_real.robot.xarm7.worker import ArmController
from dexmani_real.robot.xhand.driver import XHand
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.observation import ObservationNeeds
from dexmani_real.runtime.state import SessionState
from dexmani_real.teleop.loop import TeleopLoop
from dexmani_real.teleop.retargeting.landmarks import hand_lengths, prepare_landmarks
from dexmani_real.teleop.retargeting.solver import HandRetargeter
from dexmani_real.teleop.vr import VRController


def hand_points():
    points = np.zeros((21, 3))
    for finger in range(5):
        base = np.array([0.038 - 0.018 * finger, 0.04 if finger == 0 else 0.075, 0.0])
        direction = np.array([0.011 if finger == 0 else 0.0, 0.021, 0.006])
        points[1 + finger * 4 : 5 + finger * 4] = base + np.arange(4)[:, None] * direction
    return points


@pytest.fixture
def rig(monkeypatch, tmp_path, request):
    runtime = RealConfig()
    runtime = replace(runtime, execution=replace(runtime.execution, control_dt_s=0.05, action_steps=2))
    mapper = ActionMapper.for_mode(
        "eef", arm=runtime.arm, hand=runtime.hand, motion=runtime.motion, environment=runtime.environment
    )
    retargeter = HandRetargeter(runtime.hand_retargeting, runtime.hand)
    points = hand_points()
    retargeter.calibrate([hand_lengths(prepare_landmarks(points))] * retargeter.config.calibration_samples)
    controller = VRController(mapper, retargeter, replace(runtime.teleop, control_hz=20), np.eye(3))
    clock = NS(now=1_000_000_000, sequence=1)
    monkeypatch.setattr(time, "monotonic_ns", lambda: clock.now)
    arm = np.zeros(1, dtype=ARM_STATE_DTYPE)
    hand = np.zeros(1, dtype=HAND_STATE_DTYPE)
    arm["qpos"] = runtime.arm.home_qpos
    hand["qpos"] = np.deg2rad(runtime.hand.home_qpos_deg)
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
    rollout, needs = getattr(request, "param", (DaggerRollout, ObservationNeeds()))
    obs = NS(needs=needs, project=lambda row: {"stamp": row.control_timestamp_ns})
    if needs.hoi:
        channels.hoi_request = Mock()
        channels.hoi_request.read.return_value = ({"episode_id": 1, "after_ns": 0, "after_sequence": 0}, 1)
        channels.hoi_ring = Mock()
        obs.project = lambda row: {"stamp": row.control_timestamp_ns, "hoi_stamp": row.hoi["timestamp_ns"]}
    ep = rollout(
        SessionState(),
        runtime,
        NS(action_mode="joint", n_obs_steps=2, future_steps=5),
        episode_cancel_epoch=1,
        robot=robot,
        sensors=NS(channels=channels),
        observations=obs,
        action_mapper=mapper,
        model=model,
        max_duration_s=None,
        index=1,
        output_dir=tmp_path,
        record_raw=True,
        effective_parameters={},
        camera_snapshot=camera,
        **({"controller": controller} if rollout is DaggerRollout else {}),
    )
    ep.scheduler.started_ns = clock.now
    recorder = ep.recording.recorder = Mock()
    recorder.append.return_value = None

    def sample(interval_ns=None):
        clock.now += ep.scheduler.dt_ns if interval_ns is None else interval_ns
        clock.sequence += 1
        stamp = clock.now
        arm["timestamp_ns"] = hand["timestamp_ns"] = stamp
        vr = {
            "wrist_pos": np.zeros(3),
            "wrist_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0]),
            "landmarks": points.copy(),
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
        if needs.hoi:
            channels.hoi_ring.read.return_value = ({
                "episode_id": 1, "timestamp_ns": stamp, "source_camera_sequence": clock.sequence,
                "object_pointcloud": np.zeros((1, 3)),
            }, clock.sequence)
        return vr

    def tick(interval_ns=None):
        sample(interval_ns)
        ep.step()

    sample()
    return NS(
        ep=ep,
        controller=controller,
        recorder=recorder,
        robot=robot,
        model=model,
        clock=clock,
        arm=arm,
        hand=hand,
        points=points,
        channels=channels,
        tick=tick,
        sample=sample,
        queries=queries,
    )


def enter_expert(rig):
    rig.ep.toggle()
    for _ in range(50):
        rig.tick()
        if rig.ep.phase == "EXPERT":
            return
    pytest.fail("stationary calibrated hand did not settle")


def wait_for_policy_resume(rig):
    for _ in range(20):
        rig.tick()
        if rig.ep.phase == "POLICY":
            assert rig.ep.state == "RESUMING"
            return
    pytest.fail("stable arm did not resume policy")


def test_relative_mapping_and_absolute_teleop(rig):
    enter_expert(rig)
    ctrl = rig.controller
    robot_q, baseline, _ = ctrl.relative_hand_anchor
    for _ in range(6):
        rig.points[:] += [0.0001, 0, 0]
        rig.tick()
        submitted = rig.recorder.append.call_args.args[1]
        np.testing.assert_array_equal(submitted.hand_qpos, rig.hand["qpos"][0])
        np.testing.assert_allclose(submitted.arm_qpos, rig.arm["qpos"][0], atol=1e-7)
    absolute = baseline.copy()
    absolute[0] += 0.02
    absolute[1] = ctrl.hand_retargeter.limits[1, 0 if robot_q[1] < baseline[1] else 1]
    ctrl.hand_retargeter.retarget = Mock(return_value=(absolute, None))
    rig.points[4, 1] += 0.0001
    rig.tick()
    row, command = rig.recorder.append.call_args.args
    expected = np.clip(robot_q + (absolute - baseline), *ctrl.hand_retargeter.limits.T)
    np.testing.assert_array_equal(command.hand_qpos, expected)
    np.testing.assert_array_equal(ctrl.hand_retargeter.reference[0], absolute)
    assert expected[0] == pytest.approx(robot_q[0] + 0.02)
    assert expected[1] == absolute[1]
    ctrl.reset(row)
    target = ctrl.compute_target(row, control_ns=rig.clock.now, on_secondary_interrupt=lambda: None)
    np.testing.assert_array_equal(target.action.hand_qpos, absolute)


def start_recorder(rig, root, source):
    rec = EpisodeRecorder(root, control_hz=20, hand=rig.robot.hand)
    rec.start(
        task_label="test",
        collection_source=source,
        camera_snapshot=rig.ep.camera_snapshot,
        effective_parameters={"policy": {"checkpoint_path": "fixture.pt"}},
    )
    return rec


def test_two_interventions_export_and_resume(rig, tmp_path):
    ep = rig.ep
    rec = ep.recording.recorder = start_recorder(rig, tmp_path, ep.collection_source)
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
    with RawReader(rec.published_path) as reader:
        assert reader.num_frames == 4
        assert sum(1 for _ in reader.iter_rgb_frames()) == reader.num_frames
        np.testing.assert_array_equal(reader.segment_starts, [0, 2])
        assert reader.meta["collection_source"] == "dagger_intervention"
        assert set(VR_DATASET_SPECS) <= set(reader.data_file)
        np.testing.assert_allclose(reader["action_arm_joint_target"][:, 0], 0.0, atol=1e-7)
    replay = load_trajectory(rec.published_path, ep.runtime, segment=1)
    assert replay.raw_start_row == 2 and len(replay) == 2
    out = tmp_path / "export.zarr"
    export_zarr(tmp_path, out, processing=ExportConfig(), fields=["action", "joint_state"])
    ds = DemonstrationDataset(out, sensor_modalities=["joint_state"], obs_horizon=1, horizon=2)
    assert len(ds) == 2
    for sample in ds:
        np.testing.assert_allclose(sample["action"][:, 0], 0.0, atol=1e-7)
    np.testing.assert_array_equal(ds.sampler.indices, [[0, 0, 2], [2, 2, 4]])


def test_partial_submission_and_tracking_loss(rig):
    enter_expert(rig)
    complete = rig.recorder.append.call_count
    rig.channels.vr_connection_epoch.value += 1
    rig.tick()
    assert rig.ep.phase == "TAKEOVER_PENDING"
    assert rig.recorder.append.call_count == complete
    assert rig.robot.send_action.call_args.args[0].arm_hold
    # Distinct small wrist movements satisfy Teleop's live recovery requirement.
    for i in range(50):
        vr = rig.sample()
        vr["wrist_pos"][0] += i * 0.0001
        rig.ep.step()
        if rig.ep.phase == "EXPERT":
            break
    assert rig.ep.phase == "EXPERT"
    complete = rig.recorder.append.call_count
    previous = rig.controller.hand_retargeter.reference
    rig.robot.send_action.side_effect = HandCommandUnconfirmed("partial submission")
    with pytest.raises(HandCommandUnconfirmed):
        rig.tick()
    assert rig.controller.hand_retargeter.reference is previous
    assert rig.recorder.append.call_count == complete


@pytest.mark.parametrize(
    "source,vr", [("teleop", True), ("policy_rollout", False), ("dagger_intervention", True)]
)
def test_empty_raw_and_source_layout(rig, tmp_path, source, vr):
    rec = start_recorder(rig, tmp_path, source)
    try:
        assert ("vr_landmarks" in rec.writer.datasets) == vr
    finally:
        completion = rec.finish(save=True, reason="operator")
    assert completion.error is None and not list(tmp_path.iterdir())


@pytest.mark.parametrize("terminal", ["esc", "q", "s", "c", "d"])
def test_terminal_key_priority(rig, terminal):
    session = DaggerPolicySession(rig.ep.runtime, "fixture.pt")
    session.episode = Mock()
    session.handle_command_batch(("v", terminal))
    session.episode.stop.assert_called_once()
    session.episode.toggle.assert_not_called()


@pytest.mark.parametrize("script,raw", [("run_policy.py", True), ("run_policy_with_dagger.py", False)])
def test_cli(script, raw):
    path = Path(__file__).resolve().parents[1] / "scripts" / script

    def run(*args):
        return subprocess.run([sys.executable, str(path), *args], capture_output=True, text=True, check=False)

    help_result = run("--help")
    assert help_result.returncode == 0
    assert ("--record-raw" in help_result.stdout) == raw
    assert ("--vr-transform" in help_result.stdout) != raw
    assert "--dagger" not in help_result.stdout
    assert run("--print-config").returncode == 0
    assert run().returncode == 2


@pytest.mark.parametrize("loss", ["jump", "stale", "missing"])
def test_invalid_vr_holds_and_ignores_late_policy_result(rig, loss):
    enter_expert(rig)
    rig.model.future = Future()
    rig.model.future.set_result(np.ones((5, 19)))
    complete = rig.recorder.append.call_count
    sample = rig.sample()
    if loss == "jump":
        sample["wrist_pos"][0] += 1.0
    elif loss == "stale":
        sample["recv_ts_ns"] -= 600_000_000
    else:
        rig.channels.vr_ring.read.return_value = None
    rig.ep.step()
    assert rig.model.future is None
    assert rig.ep.scheduler.query is rig.ep.scheduler.plan is None
    assert rig.recorder.append.call_count == complete
    assert rig.ep.phase == "TAKEOVER_PENDING"
    assert rig.robot.send_action.call_args.args[0].arm_hold
    rig.recorder.mark_gap.assert_called()
    rig.ep.toggle()
    assert rig.ep.phase == "TAKEOVER_PENDING"


def test_takeover_requires_new_stationary_confirmed_feedback(rig):
    ep = rig.ep
    ep.toggle()
    rig.robot.hand_feedback_pending = True
    for _ in range(5):
        rig.tick()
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


@pytest.mark.parametrize("mode", ["eef", "joint"])
def test_expert_startup_uses_policy_period_and_vr_calibration(rig, monkeypatch, mode):
    from dexmani_real.deployment.session import PolicySession
    from dexmani_real.runtime.lifecycle import VR_READY_TIMEOUT_S, SensorWorkers
    from dexmani_real.sensor.vr import run_vr

    runtime = replace(
        rig.ep.runtime, hand_retargeting=replace(rig.ep.runtime.hand_retargeting, calibration_samples=3)
    )
    session = DaggerPolicySession(runtime, "fixture.pt")
    monkeypatch.setattr(PolicySession, "prepare_resources", lambda self: None)
    monkeypatch.setattr(PolicySession, "start_devices", lambda self: None)
    session.action_mapper = (
        rig.controller.action_mapper
        if mode == "eef"
        else ActionMapper.for_mode(
            mode,
            arm=runtime.arm,
            hand=runtime.hand,
            motion=runtime.motion,
            environment=runtime.environment,
        )
    )
    session.info = NS(action_mode=mode)
    session.effective_parameters = {"policy": {"checkpoint_path": "fixture.pt"}}
    session.prepare_resources()
    assert session.record_raw and session.controller.config.control_hz == 20
    assert (session.action_mapper is session.controller.action_mapper) == (mode == "eef")
    session.process_context = Mock()
    session.sensors = SensorWorkers(rig.channels)
    session.sensors.start = Mock()
    session.robot = rig.robot
    session.robot.service_idle.side_effect = rig.sample
    session.startup_allowed = Mock(return_value=True)
    session.check_startup = Mock()
    session.start_devices()
    session.process_context.Process.assert_called_once_with(
        name="vr",
        target=run_vr,
        args=(rig.channels, runtime.vr),
        kwargs={"hand_enabled": True},
    )
    assert session.sensors.start.call_args.kwargs["timeout_s"] == VR_READY_TIMEOUT_S
    assert session.effective_parameters["policy"]["checkpoint_path"] == "fixture.pt"
    assert session.controller.hand_retargeter.calibration.palm_width > 0.0


def test_expired_expert_lease_ends_rollout(rig):
    enter_expert(rig)
    submissions = rig.robot.send_action.call_count
    rig.clock.now = rig.ep.expert_deadline_ns
    rig.tick()
    assert rig.ep.finished
    assert rig.ep.result.termination_details == "target_expired"
    assert rig.robot.send_action.call_count == submissions


def test_policy_reads_camera_metadata_until_expert_control(rig):
    rig.tick()
    camera_read = rig.channels.camera_ring.read
    assert camera_read.call_args.kwargs["fields"] == ("timestamp_ns",)
    rig.ep.observations.needs = ObservationNeeds(camera_fields=("rgb",))
    rig.tick()
    assert camera_read.call_args.kwargs["fields"] == ("timestamp_ns", "rgb")
    enter_expert(rig)
    assert camera_read.call_args.kwargs["fields"] == ("timestamp_ns", "rgb", "depth")


@pytest.mark.parametrize("when", ["toggle", "retarget"])
def test_handover_cannot_replace_expired_expert_command(rig, when):
    enter_expert(rig)
    ep = rig.ep
    count = rig.robot.send_action.call_count
    if when == "toggle":
        rig.clock.now = ep.expert_deadline_ns
        ep.toggle()
    else:
        compute = rig.controller.compute_target

        def delayed_target(*args, **kwargs):
            target = compute(*args, **kwargs)
            rig.clock.now = ep.expert_deadline_ns
            rig.channels.vr_connection_epoch.value += 1
            return target

        rig.controller.compute_target = delayed_target
        rig.tick()
    assert ep.result.termination_details == "target_expired"
    assert rig.robot.send_action.call_count == count


def test_return_to_same_palm_shape_respects_speed_bound(rig):
    enter_expert(rig)
    solver = rig.controller.hand_retargeter
    robot_origin, human_origin, _ = rig.controller.relative_hand_anchor
    # A previously committed absolute hand solution away from the anchor.
    away = human_origin.copy()
    away[0] = solver.limits[0, int(human_origin[0] < solver.limits[0].mean())]
    solver.commit(away, timestamp_ns=rig.clock.now)
    last = away
    for _ in range(40):
        rig.tick()
        current = solver.reference[0]
        assert np.max(np.abs(current - last)) <= solver.config.max_joint_speed_rad_s * 0.05 + 1e-12
        last = current
    np.testing.assert_allclose(last, human_origin, atol=1e-12)
    command = rig.recorder.append.call_args.args[1]
    np.testing.assert_allclose(command.hand_qpos, robot_origin, atol=1e-12)


def test_reused_hand_packet_is_not_a_new_anchor_sample(rig):
    rig.ep.toggle()
    for i in range(80):
        vr = rig.sample()
        vr["landmarks_sequence_id"] = i // 2
        rig.ep.step()
        if rig.ep.phase == "EXPERT":
            break
    assert rig.ep.phase == "EXPERT"
    rig.recorder.append.assert_called_once()


def test_teleop_period_must_fit_expert_lease():
    cfg = RealConfig().teleop
    assert replace(cfg, control_hz=20).validate() == 50_000_000
    with pytest.raises(ValueError, match="target_max_age_s"):
        replace(cfg, control_hz=1 / cfg.target_max_age_s).validate()


def test_policy_return_waits_for_feedback_sampled_after_hold(rig):
    enter_expert(rig)
    rig.clock.now += 1  # 返回键发生在最后一个专家反馈样本之后。
    rig.ep.toggle()
    for device in (rig.arm, rig.hand):
        rig.sample()
        device["timestamp_ns"] = rig.ep.hold_ns - 1
        rig.ep.step()
        assert rig.ep.phase == "RETURN_PENDING"
        assert not rig.queries
    wait_for_policy_resume(rig)
    rig.tick()
    assert rig.queries[-1][1]


@pytest.mark.parametrize("rig", [(DaggerRollout, ObservationNeeds(hoi=True))], indirect=True)
def test_hoi_loss_during_policy_return_uses_confirmed_hand_hold(rig):
    ep, robot = rig.ep, rig.robot
    actions = np.tile(np.r_[rig.arm["qpos"][0], rig.hand["qpos"][0]], (5, 1))
    actions[:, 0] = 0.123
    rig.tick()
    rig.model.future.set_result(actions)
    rig.tick()
    assert ep.history and ep.scheduler.plan is not None

    enter_expert(rig)
    ep.toggle()
    assert ep.phase == "RETURN_PENDING"
    wait_for_policy_resume(rig)
    assert ep.phase == "POLICY" and ep.state == "RESUMING" and ep.hold_ns is not None
    assert ep.scheduler.query is not None and ep.scheduler.plan is None
    stale_prediction = rig.model.future
    assert len(rig.queries) == 2 and robot.send_action.call_args.args[0].arm_hold

    ep._begin_return = Mock(wraps=ep._begin_return)
    ep._hold = Mock(wraps=ep._hold)
    ep.arm_standstill.reset = Mock(wraps=ep.arm_standstill.reset)
    # A tracking failure leaves the last valid HOI frame in the active episode's ring.
    hoi_read = rig.channels.hoi_ring.read
    last_frame = hoi_read.return_value
    hoi_read.side_effect = lambda **kwargs: last_frame
    expires_ns = last_frame[0]["timestamp_ns"] + int(ep.runtime.execution.hoi_max_age_s * 1e9)
    while rig.clock.now + ep.scheduler.dt_ns < expires_ns:
        rig.tick()
    assert ep.state == "RESUMING" and ep.phase == "POLICY"
    send_action = robot.send_action.side_effect
    robot.send_action.reset_mock()
    robot.hold_hand.reset_mock()

    def publish_hold(command, **kwargs):
        assert command.arm_hold
        if robot.send_action.call_count == 1:
            robot.hand_feedback_pending = True  # Pending by the time the parent checks the hand.
        rig.clock.now += 3_000_000
        published = rig.clock.now
        rig.clock.now += 1_000_000  # The mailbox write precedes the return from send_action.
        return published

    robot.send_action.side_effect = publish_hold

    refresh_ns = int(HOLD_REFRESH_S * 1e9)

    def check_refresh(arm_count, hand_count):
        assert ep.state == "HOI_HOLD" and ep.phase == "POLICY" and ep.hold_ns is None
        assert robot.send_action.call_count == arm_count and robot.hold_hand.call_count == hand_count
        assert ep.next_hold_ns == rig.clock.now - 1_000_000 + refresh_ns
        assert not ep.history and ep.scheduler.query is ep.scheduler.plan is None
        assert len(rig.queries) == 2
        ep.arm_standstill.reset.assert_called_once_with()

    rig.tick()
    check_refresh(1, 0)
    ep.arm_standstill.observe = Mock(wraps=ep.arm_standstill.observe)
    rig.tick(ep.next_hold_ns - rig.clock.now)
    check_refresh(2, 0)

    robot.hand_feedback_pending = False
    rig.tick(ep.next_hold_ns - rig.clock.now)
    check_refresh(3, 1)
    robot.hold_hand.assert_called_once_with(check_abort=ep.check_motion)

    hoi_read.side_effect = None
    rig.tick()
    recovered_frame = hoi_read.return_value
    restored_ns = recovered_frame[0]["timestamp_ns"]
    hoi_read.side_effect = lambda **kwargs: recovered_frame
    assert ep.state == "HOI_HOLD"  # Parent waits for the invalidated prediction to drain.
    stale_prediction.set_result(actions)
    rig.tick()
    assert ep.state == "RESUMING" and ep.phase == "POLICY" and ep.hold_ns is None
    assert not ep.history and ep.scheduler.query is ep.scheduler.plan is None
    assert len(rig.queries) == 2

    rig.tick()
    assert ep.state == "RESUMING" and ep.scheduler.query is not None and ep.scheduler.plan is None
    assert len(rig.queries) == 3
    rows, reset = rig.queries[-1]
    assert reset and len(rows) == ep.policy_info.n_obs_steps
    assert all(row == {"stamp": rig.clock.now, "hoi_stamp": restored_ns} for row in rows)
    assert robot.send_action.call_count == 3
    robot.send_action.side_effect = send_action
    fresh_actions = actions.copy()
    fresh_actions[:, 0] = 0.024
    rig.model.future.set_result(fresh_actions)
    rig.tick()
    assert robot.send_action.call_count == 4
    assert robot.send_action.call_args.args[0].arm_qpos[0] == 0.024
    assert ep.state == "RUNNING" and ep.phase == "POLICY" and ep.hold_ns is None
    assert rig.clock.now - restored_ns < int(STANDSTILL_DWELL_S * 1e9)
    ep.arm_standstill.observe.assert_not_called()
    ep.arm_standstill.reset.assert_called_once_with()
    ep._begin_return.assert_not_called()
    ep._hold.assert_not_called()


@pytest.mark.parametrize("rig", [(DaggerRollout, ObservationNeeds(hoi=True))], indirect=True)
def test_handover_refresh_due_while_reading_valid_hoi(rig):
    ep = rig.ep
    rig.tick()  # Keep the original prediction in flight until just before the refresh.
    enter_expert(rig)
    ep.toggle()
    deadline = ep.next_hold_ns
    while rig.clock.now + ep.scheduler.dt_ns < deadline:
        rig.tick()
    rig.model.future.set_result(np.zeros((5, 19)))
    rig.sample(deadline - rig.clock.now - 1)

    def read_hoi(*, fields):
        rig.clock.now += 1  # Parent now owes a handover refresh in this same control tick.
        return rig.channels.hoi_ring.read.return_value

    rig.channels.hoi_ring.read.side_effect = read_hoi
    rig.robot.send_action.reset_mock()
    rig.robot.hold_hand.reset_mock()
    ep.step()
    assert ep.state == "RESUMING" and ep.phase == "RETURN_PENDING"
    assert ep.hold_ns == deadline
    rig.robot.send_action.assert_called_once()
    assert rig.robot.send_action.call_args.args[0].arm_hold
    rig.robot.hold_hand.assert_called_once_with(check_abort=ep.check_motion)
    assert not ep.history and ep.scheduler.query is ep.scheduler.plan is None
    assert len(rig.queries) == 1


def test_handover_holds_measured_hand_after_arm_publication(rig):
    ep = rig.ep
    robot = Robot(ep.runtime.arm, ep.runtime.hand, motion=ep.runtime_state.motion)
    robot.hand = XHand(ep.runtime.hand)
    robot.hand_feedback.snapshot = lambda: rig.hand.copy()
    writes = []

    def hand_write(target, **kwargs):
        kwargs["check_abort"]()
        assert rig.robot.send_action.call_args.args[0].arm_hold
        writes.append(target.copy())
        rig.clock.now += 3_000_000  # hand acknowledgement follows the arm publication

    robot.hand.send_position = hand_write
    rig.robot.hold_hand.side_effect = robot.hold_hand
    enter_expert(rig)
    np.testing.assert_array_equal(writes[0], rig.hand["qpos"][0])
    # The measured fingers now differ from the last expert command.
    rig.hand["qpos"][0, 0] += 0.01
    rig.sample()
    ep.toggle()
    np.testing.assert_array_equal(writes[-1], rig.hand["qpos"][0])
    assert ep.hold_ns == rig.clock.now > rig.hand["timestamp_ns"][0]
    assert ep.next_hold_ns == ep.hold_ns - 3_000_000 + int(HOLD_REFRESH_S * 1e9)
    assert ep.phase == "RETURN_PENDING"


@pytest.mark.parametrize("returning", [False, True])
def test_unconfirmed_hand_hold_aborts_after_arm_publication(rig, returning):
    if returning:
        enter_expert(rig)
    previous_hold = getattr(rig.ep, "hold_ns", None)
    rig.robot.hold_hand.return_value = False
    rig.hand["timestamp_ns"] = 0
    with pytest.raises(FeedbackUnavailable, match="hold not confirmed"):
        rig.ep.toggle()
    assert rig.robot.send_action.call_args.args[0].arm_hold
    assert getattr(rig.ep, "hold_ns", None) == previous_hold
    assert not rig.queries


@pytest.mark.parametrize("device", ["arm", "hand"])
def test_return_stale_feedback_terminates_even_with_inflight_future(rig, device):
    enter_expert(rig)
    rig.ep.toggle()
    rig.model.future = Future()
    rig.sample()
    getattr(rig, device)["timestamp_ns"] = 0
    with pytest.raises(FeedbackUnavailable, match="stale"):
        rig.ep.step()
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
    wait_for_policy_resume(rig)
    # A refresh in RESUMING must also fence off older feedback.
    rig.clock.now = ep.next_hold_ns
    rig.tick()
    assert len(rig.queries) == 1 and ep.scheduler.query is None
    rig.model.future.set_result(np.zeros((5, 19)))
    wait_for_policy_resume(rig)
    assert len(rig.queries) == 2 and rig.queries[-1][1]


@pytest.mark.parametrize("entry", ["teleop", "dagger"])
def test_fresh_static_pose_warns_once_per_interval(rig, caplog, entry):
    ep = rig.ep
    if entry == "teleop":
        loop = TeleopLoop(ep.runtime_state, ep.runtime, rig.robot, control_dt_ns=ep.scheduler.dt_ns,
                          task_label="test", sensors=ep.sensors, controller=rig.controller, recording_dir=None,
                          max_duration_s=None, keyboard=None, audio=None, timing=Mock())
        loop.target_deadline_ns = rig.clock.now + 10**10

        def step():
            vr = dict(rig.sample(), sequence_id=rig.clock.sequence)
            return loop.accept_vr_observation(NS(vr=vr, control_timestamp_ns=rig.clock.now))
    else:
        enter_expert(rig)

        def step():
            count = rig.recorder.append.call_count
            rig.tick()
            return rig.recorder.append.call_count == count + 1

    step()
    for cycle in range(2):
        rig.points[4, 1] += 0.00001
        assert step()
        for _ in range(9):  # 450 ms
            assert step()
        assert caplog.text.count("疑似追踪冻结") == cycle
        assert step()  # 500 ms
        for _ in range(4):
            assert step()
        assert caplog.text.count("疑似追踪冻结") == cycle + 1
    if entry == "teleop":
        assert loop.timing.add.call_count == 2
    else:
        assert ep.phase == "EXPERT" and not ep.finished


def test_cli_argument_types_and_independent_imports(monkeypatch):
    assert positive_int("1") == 1
    assert nonnegative_int("0") == 0
    assert duration_budget("NoNe") is None
    assert duration_budget("-0.5") == -0.5
    with pytest.raises(argparse.ArgumentTypeError):
        positive_int("0")
    with pytest.raises(argparse.ArgumentTypeError):
        nonnegative_int("-1")
    for parse in (positive_int, nonnegative_int, duration_budget):
        with pytest.raises(ValueError):
            parse("abc")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setitem(sys.modules, "run_policy", None)
    for name in ("run_policy", "run_policy_with_dagger"):
        spec = importlib.util.spec_from_file_location("standalone_entry", root / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.build_parser().parse_args(["--seed", "0"]).seed == 0


def test_repeat_warning_ignores_ring_reread_and_restarts_after_reconnect(rig, caplog):
    enter_expert(rig)
    rig.points[4, 1] += 0.00001
    rig.tick()
    for _ in range(9):
        rig.tick()
    last_packet = rig.channels.vr_ring.read.return_value
    rig.sample()
    rig.channels.vr_ring.read.return_value = last_packet
    rig.ep.step()  # same ring sequence at the 500 ms threshold
    assert "疑似追踪冻结" not in caplog.text

    rig.channels.vr_connection_epoch.value += 1
    rig.tick()
    assert rig.ep.phase == "TAKEOVER_PENDING"
    for i in range(50):
        vr = rig.sample()
        vr["wrist_pos"][0] = i * 0.0001
        rig.ep.step()
        if rig.ep.phase == "EXPERT":
            break
    assert rig.ep.phase == "EXPERT"
    assert "疑似追踪冻结" not in caplog.text
    for _ in range(11):
        rig.tick()
    assert caplog.text.count("疑似追踪冻结") == 1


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


@pytest.mark.parametrize("recovering", [False, True])
def test_first_expert_command_waits_if_arm_moves_during_retarget(rig, monkeypatch, recovering):
    ep = rig.ep
    if recovering:
        enter_expert(rig)
        rig.channels.vr_connection_epoch.value += 1
        rig.tick()
    else:
        ep.toggle()
    frames = rig.recorder.append.call_count
    compute = rig.controller.compute_target

    def move_during_solve(*args, **kwargs):
        target = compute(*args, **kwargs)
        rig.arm["qvel"][0, 0] = 2 * ep.runtime.arm.standstill_velocity_tolerance_rad_s
        return target

    def live_tick():
        vr = rig.sample()
        vr["wrist_pos"][0] = rig.clock.sequence * 0.0001
        ep.step()

    monkeypatch.setattr(rig.controller, "compute_target", move_during_solve)
    for _ in range(40):
        live_tick()
        if rig.arm["qvel"][0, 0] > 0:
            break
    assert rig.arm["qvel"][0, 0] > 0
    assert ep.phase == "TAKEOVER_PENDING"
    assert rig.robot.send_action.call_args.args[0].arm_hold
    assert rig.recorder.append.call_count == frames
    monkeypatch.setattr(rig.controller, "compute_target", compute)
    rig.arm["qvel"] = 0
    if recovering:
        for _ in range(20):
            rig.tick()
        assert ep.phase == "TAKEOVER_PENDING"
        assert rig.recorder.append.call_count == frames
    for _ in range(50):
        live_tick()
        if ep.phase == "EXPERT":
            break
    assert ep.phase == "EXPERT" and rig.recorder.append.call_count == frames + 1


def test_duration_expiry_takes_priority_over_toggle(rig):
    rig.ep.max_duration_ns = rig.ep.scheduler.dt_ns
    rig.sample()
    rig.ep.toggle()
    assert rig.ep.finished
    rig.robot.send_action.assert_not_called()
    rig.robot.hold_hand.assert_not_called()


@pytest.mark.parametrize("rig", [(cls, ObservationNeeds(hoi=True)) for cls in (Rollout, DaggerRollout)], indirect=True)
def test_hoi_refresh_follows_mailbox_publication_during_pending_hand(rig):
    ep = rig.ep
    rig.channels.hoi_ring.read.side_effect = lambda **kwargs: None
    rig.robot.hand_feedback_pending = True

    def publish(command, **kwargs):
        assert command.arm_hold
        rig.clock.now += 3_000_000
        return rig.clock.now

    rig.robot.send_action.side_effect = publish
    rig.tick()
    refresh_ns = int(HOLD_REFRESH_S * 1e9)
    assert ep.state == "HOI_HOLD"
    assert ep.next_hold_ns == rig.clock.now + refresh_ns
    rig.robot.send_action.assert_called_once()
    rig.robot.hold_hand.assert_not_called()

    rig.tick(ep.next_hold_ns - 1 - rig.clock.now)
    assert rig.robot.send_action.call_count == 1
    rig.tick(ep.next_hold_ns - rig.clock.now)
    assert ep.next_hold_ns == rig.clock.now + refresh_ns
    assert rig.robot.send_action.call_count == 2
    rig.robot.hold_hand.assert_not_called()

    def lose_confirmation(**kwargs):
        rig.robot.hand_feedback_pending = True
        return False

    rig.robot.hand_feedback_pending = False
    rig.robot.hold_hand.side_effect = lose_confirmation
    rig.tick(ep.next_hold_ns - rig.clock.now)
    assert rig.robot.send_action.call_count == 3
    assert ep.next_hold_ns == rig.clock.now + refresh_ns
    rig.robot.hand_feedback_pending = False
    rig.robot.hold_hand.side_effect = None
    rig.tick(ep.next_hold_ns - rig.clock.now)
    assert rig.robot.send_action.call_count == 4
    assert rig.robot.hold_hand.call_count == 2
    assert not rig.queries

    rig.channels.hoi_ring.read.side_effect = None
    rig.tick()
    assert ep.state == "RESUMING"
    rig.tick()
    assert rig.queries[-1][1]


@pytest.mark.parametrize("disturbance", ["velocity", "drift", "gap", "reset", "home"])
def test_standstill_tracker_requires_continuous_source_evidence(disturbance):
    cfg = RealConfig().arm
    arm = np.zeros(1, dtype=ARM_STATE_DTYPE)
    target = np.zeros(7) if disturbance == "home" else None
    tracker = ArmStandstillTracker(cfg, target=target)
    start = 1_000_000_000
    dwell = int(STANDSTILL_DWELL_S * 1e9)
    interval = dwell // 3

    def observe(stamp, latency=0):
        arm["timestamp_ns"] = stamp
        return tracker.observe(arm, observed_ns=stamp + latency)

    assert not observe(start, latency=1)
    for i in range(1, 4):
        assert not observe(start + i * interval)
    # The first SDK read took 1 ns. Time spent re-reading the last snapshot cannot complete the dwell.
    stamp = start + dwell
    assert not tracker.observe(arm, observed_ns=stamp + 50)
    stamp += 100
    assert observe(stamp)
    assert tracker.observe(arm, observed_ns=stamp + 1)
    stamp += interval
    if disturbance == "reset":
        tracker.reset()
    elif disturbance == "gap":
        stamp += int(cfg.feedback_max_age_s * 1e9)
    elif disturbance == "drift":
        arm["qpos"][0, 0] += 2 * cfg.standstill_position_tolerance_rad
    else:
        if disturbance == "velocity":
            arm["qvel"][0, 0] = 2 * cfg.standstill_velocity_tolerance_rad_s
        else:
            arm["qpos"][0, 0] = HOME_POSITION_TOLERANCE_RAD + 0.0001
        for _ in range(5):
            assert not observe(stamp)
            stamp += interval
        arm["qvel"] = 0
        arm["qpos"] = HOME_POSITION_TOLERANCE_RAD if disturbance == "home" else 0.0
    for i in range(3):
        assert not observe(stamp + i * interval)
    assert observe(stamp + dwell)


@pytest.mark.parametrize("mode", ["settle", "current_stale", "gap", "home_timeout", "abort"])
def test_owner_wait_settled_polls_with_original_errors(monkeypatch, mode):
    cfg = RealConfig().arm
    now = 1_000_000_000
    started = now
    reads = []
    interval = round(1e9 / cfg.feedback_hz)
    age_ns = int(cfg.feedback_max_age_s * 1e9)
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)

    def wait(seconds):
        nonlocal now
        now += round(seconds * 1e9)
        if mode == "gap":
            now += age_ns

    def read():
        nonlocal now
        reads.append(now)
        now += age_ns if mode == "current_stale" else 1
        return np.zeros(7), np.zeros(7)

    def check_abort():
        if mode == "abort" and reads:
            raise InterruptedError("cancelled while reading")

    io = Mock()
    io.stop.wait.side_effect = wait
    ctrl = ArmController(cfg, io, None, NS(read=read))
    deadline = started + 500_000_000

    def run():
        ctrl.wait_settled(check_abort, stage="fixture", deadline_ns=deadline,
                          target=np.ones(7) if mode == "home_timeout" else np.zeros(7))

    if mode == "settle":
        run()
        assert reads == list(range(started, reads[-1] + 1, interval))
        dwell = int(STANDSTILL_DWELL_S * 1e9)
        assert reads[-2] - (started + 1) < dwell <= reads[-1] - (started + 1)
    elif mode == "abort":
        with pytest.raises(InterruptedError, match="cancelled"):
            run()
        assert len(reads) == 1
    elif mode == "home_timeout":
        with pytest.raises(TimeoutError, match="dwell not confirmed"):
            run()
        assert now == deadline
    else:
        with pytest.raises(FeedbackUnavailable, match="current arm" if mode == "current_stale" else "feedback gap"):
            run()


def test_freeze_interval_begins_at_committed_expert_frame_each_time(rig, caplog):
    ep = rig.ep
    for intervention in range(2):
        ep.toggle()
        rig.arm["qvel"] = 2 * ep.runtime.arm.standstill_velocity_tolerance_rad_s
        for _ in range(12):  # 600 ms static wrist/landmarks while waiting for standstill
            rig.tick()
        assert ep.phase == "TAKEOVER_PENDING"
        assert caplog.text.count("疑似追踪冻结") == intervention
        rig.arm["qvel"] = 0
        while_waiting = rig.recorder.append.call_count
        for _ in range(40):
            rig.tick()
            if ep.phase == "EXPERT":
                break
        assert ep.phase == "EXPERT" and rig.recorder.append.call_count == while_waiting + 1
        for _ in range(9):
            rig.tick()
        assert caplog.text.count("疑似追踪冻结") == intervention
        rig.tick()  # 500 ms after the first accepted expert observation
        assert caplog.text.count("疑似追踪冻结") == intervention + 1
        ep.toggle()
        wait_for_policy_resume(rig)
        rig.tick()
        actions = np.tile(np.r_[rig.arm["qpos"][0], rig.hand["qpos"][0]], (5, 1))
        rig.model.future.set_result(actions)
        rig.tick()
        assert ep.state == "RUNNING"


def test_return_dwell_reset_at_refresh_and_after_sampling_gap(rig):
    enter_expert(rig)
    ep = rig.ep
    ep.toggle()
    rig.model.future = Future()
    # Stay in RETURN_PENDING long enough to build a settled interval before the periodic refresh.
    while rig.clock.now + ep.scheduler.dt_ns < ep.next_hold_ns:
        rig.tick()
    previous_hold = ep.hold_ns
    rig.model.future.set_result(np.zeros((5, 19)))
    rig.tick()
    assert ep.hold_ns > previous_hold
    for _ in range(4):
        rig.tick()
        assert ep.phase == "RETURN_PENDING"
    # A fresh new sample after a gap cannot bridge the earlier interval.
    rig.clock.now += int(ep.runtime.arm.feedback_max_age_s * 1e9)
    for _ in range(6):
        rig.tick()
        assert ep.phase == "RETURN_PENDING" and not rig.queries
    rig.tick()
    assert ep.phase == "POLICY" and ep.state == "RESUMING"


@pytest.mark.parametrize("after_takeover", ["return", "reconnect"])
def test_slow_policy_handover_with_faster_feedback_service(rig, after_takeover):
    ep = rig.ep
    ep.runtime = replace(ep.runtime, execution=replace(ep.runtime.execution, control_dt_s=0.25))
    ep.scheduler.dt_ns = 250_000_000
    ep.scheduler.started_ns = rig.clock.now
    rig.controller.config = replace(rig.controller.config, control_hz=4, target_max_age_s=0.4)
    rig.controller.config.validate()

    def feedback_tick(*, live_wrist=False):
        vr = rig.sample(interval_ns=50_000_000)
        if live_wrist:
            vr["wrist_pos"][0] = rig.clock.sequence * 0.0001
        ep.step()

    ep.toggle()
    for _ in range(100):
        feedback_tick()
        if ep.phase == "EXPERT":
            break
    assert ep.phase == "EXPERT"
    if after_takeover == "return":
        ep.toggle()
        actions = np.tile(np.r_[rig.arm["qpos"][0], rig.hand["qpos"][0]], (5, 1))
        for _ in range(40):
            feedback_tick()
            if rig.model.future is not None and not rig.model.future.done():
                rig.model.future.set_result(actions)
            if ep.phase == "POLICY" and ep.state == "RUNNING":
                break
        assert ep.phase == "POLICY" and ep.state == "RUNNING"
        assert len(rig.queries) == 1 and rig.queries[0][1]
        assert not rig.robot.send_action.call_args.args[0].arm_hold
    else:
        rig.channels.vr_connection_epoch.value += 1
        for _ in range(5):
            feedback_tick()
        assert ep.phase == "TAKEOVER_PENDING"
        frames = rig.recorder.append.call_count
        rig.arm["qvel"] = 2 * ep.runtime.arm.standstill_velocity_tolerance_rad_s
        for _ in range(20):
            feedback_tick(live_wrist=True)
        rig.arm["qvel"] = 0
        # At +500 ms the arm has settled, but only two wrist packets belong to this dwell.
        for _ in range(10):
            feedback_tick(live_wrist=True)
            assert ep.phase == "TAKEOVER_PENDING"
        for _ in range(10):
            feedback_tick(live_wrist=True)
            if ep.phase == "EXPERT":
                break
        assert ep.phase == "EXPERT"
        assert rig.recorder.append.call_count == frames + 1


def test_recovery_requires_live_wrist_until_hand_anchor_converges(rig, monkeypatch):
    enter_expert(rig)
    rig.channels.vr_connection_epoch.value += 1
    rig.tick()
    frames = rig.recorder.append.call_count
    retargeter = rig.controller.hand_retargeter
    with monkeypatch.context() as patch:
        # Keep the hand estimate changing while fresh wrist packets confirm tracking.
        patch.setattr(retargeter, "anchor_step", lambda *args: (np.full(12, rig.clock.sequence * 0.01), None))
        for i in range(12):
            vr = rig.sample()
            vr["wrist_pos"][0] = i * 0.0001
            rig.ep.step()
    for _ in range(25):
        vr = rig.sample()
        vr["wrist_pos"][0] = 0.0011
        rig.ep.step()
    assert rig.ep.phase == "TAKEOVER_PENDING" and rig.recorder.append.call_count == frames
    for i in range(40):
        vr = rig.sample()
        vr["wrist_pos"][0] = 0.0011 + i * 0.0001
        rig.ep.step()
        if rig.ep.phase == "EXPERT":
            break
    assert rig.ep.phase == "EXPERT" and rig.recorder.append.call_count == frames + 1


@pytest.mark.parametrize("pending", ["TAKEOVER_PENDING", "RETURN_PENDING"])
def test_cached_arm_feedback_cannot_finish_handover_dwell(rig, pending):
    ep = rig.ep
    if pending == "RETURN_PENDING":
        enter_expert(rig)
    ep.toggle()
    count = rig.recorder.append.call_count
    for _ in range(5):  # First stable observation at +50 ms, latest source timestamp at +250 ms.
        rig.tick()
        assert ep.phase == pending
    stamp = rig.clock.now
    for _ in range(2):  # +350 ms host time, but still only 200 ms of observed stability.
        rig.sample()
        rig.arm["timestamp_ns"] = stamp
        ep.step()
        assert ep.phase == pending
    assert rig.recorder.append.call_count == count and not rig.queries
    for _ in range(15):
        rig.tick()
        if ep.phase != pending:
            break
    assert ep.phase == ("EXPERT" if pending == "TAKEOVER_PENDING" else "POLICY")


def test_first_expert_commit_failure_never_starts_freeze_monitor(rig):
    ep = rig.ep
    rig.controller.commit = Mock(side_effect=RuntimeError("commit failed"))
    ep.toggle()
    with pytest.raises(RuntimeError, match="commit failed"):
        for _ in range(50):
            rig.tick()
    assert ep.phase == "TAKEOVER_PENDING" and ep.pose_repeat.since_ns is None
    rig.recorder.append.assert_not_called()
