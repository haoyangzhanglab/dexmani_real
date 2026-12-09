import multiprocessing as mp
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.real import RealConfig
from dexmani_real.config.teleop import HandRetargetingConfig, TeleopConfig
from dexmani_real.control.actions import ActionResult
from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.geometry.hand import (
    FINGER_CHAINS,
    HandGeometryRejected,
    hand_lengths,
    prepare_landmarks,
)
from dexmani_real.ipc.sensors import SensorChannels
from dexmani_real.robot.commands import (
    CommandSubmission,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    HandWrite,
    RobotCommand,
)
from dexmani_real.robot.system import RobotState
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.state import INITIAL_STATE_TIMEOUT_S, SessionState
from dexmani_real.teleop.loop import TeleopLoop
from dexmani_real.teleop.retargeting.filtering import HandLandmarkFilter
from dexmani_real.teleop.retargeting.landmarks import HandCalibration
from dexmani_real.teleop.tracking import VR_RECOVERY_SAMPLES
from dexmani_real.teleop.vr import VRController, VRTarget


@pytest.fixture
def hand_landmarks():
    points = np.zeros((21, 3))
    points[FINGER_CHAINS, 0] = 0.02 * np.arange(-2, 3)[:, None]
    points[FINGER_CHAINS, 1] = 0.05 + 0.024 * np.arange(4)
    points[FINGER_CHAINS[0], 0] -= 0.01 * np.arange(4)
    return points


def test_landmark_filter_uses_only_committed_packets_and_restarts_after_a_gap(hand_landmarks):
    points = hand_landmarks
    lengths = hand_lengths(points)
    calibration = HandCalibration(lengths[:15].reshape(5, 3), lengths[15])
    config = HandRetargetingConfig()
    tracker = HandLandmarkFilter(config)
    start = 1_000_000_000
    first = tracker.propose(prepare_landmarks(points), calibration, timestamp_ns=start, sequence_id=1)
    tracker.commit(first)

    points[FINGER_CHAINS[1], 1] += 0.006
    points[8, 2] += 0.01
    changed = prepare_landmarks(points)
    fresh = HandLandmarkFilter(config).propose(changed, calibration, timestamp_ns=start, sequence_id=1)
    candidate = tracker.propose(changed, calibration, timestamp_ns=start + 20_000_000, sequence_id=2)
    # The index MCP moves away from the wrist and the distal phalanx tilts.
    for a, b in ((0, 5), (7, 8)):
        filtered = candidate.landmarks[b] - candidate.landmarks[a]
        assert not np.allclose(filtered, first.landmarks[b] - first.landmarks[a])
        assert not np.allclose(filtered, fresh.landmarks[b] - fresh.landmarks[a])
    duplicate = tracker.propose(changed, calibration, timestamp_ns=start, sequence_id=1)
    np.testing.assert_array_equal(duplicate.landmarks, first.landmarks)

    tracker.commit(candidate)
    with pytest.raises(HandGeometryRejected, match="different receive timestamp"):
        tracker.propose(changed, calibration, timestamp_ns=start + 20_000_001, sequence_id=2)
    at_limit = tracker.propose(changed, calibration, timestamp_ns=candidate.timestamp_ns + 500_000_000, sequence_id=3)
    assert not np.allclose(at_limit.landmarks, fresh.landmarks)
    restarted = tracker.propose(changed, calibration, timestamp_ns=candidate.timestamp_ns + 500_000_001, sequence_id=3)
    np.testing.assert_array_equal(restarted.landmarks, fresh.landmarks)


@pytest.mark.parametrize("tau_s", [0.02 / np.log(4.0), 0.0], ids=["smoothed", "unsmoothed"])
def test_hand_retargeter_smoothing_at_joint_limits(tau_s, hand_landmarks):
    from dexmani_real.teleop.retargeting.solver import HandRetargeter

    hand = RealConfig().hand
    config = HandRetargetingConfig(smoothing_tau_s=tau_s)
    retargeter = HandRetargeter(config, hand)
    retargeter.calibrate(np.tile(hand_lengths(hand_landmarks), (config.calibration_samples, 1)))

    lower, upper = np.array(hand.qpos_min_rad), np.array(hand.qpos_max_rad)
    at_lower = np.arange(len(lower)) % 2 == 0
    previous = np.where(at_lower, lower + 0.01, upper - 0.01)
    solution = np.where(at_lower, lower, upper)
    retargeter.reset(previous, timestamp_ns=1)
    retargeter.optimizer = Mock()
    retargeter.optimizer.optimize.return_value = solution
    retargeter.optimizer.last_optimum_value.return_value = 0.0

    result, error, _ = retargeter.propose_target(
        hand_landmarks, timestamp_ns=20_000_001, filter_timestamp_ns=20_000_001, sequence_id=1,
    )
    assert error is None
    assert np.all((lower <= result) & (result <= upper))
    if tau_s == 0:
        np.testing.assert_array_equal(result, solution)
    else:
        np.testing.assert_allclose(result, 0.25 * previous + 0.75 * solution, rtol=0, atol=1e-15)


def test_vr_commit_uses_the_device_timestamps():
    retargeter = Mock()
    controller = VRController(Mock(), retargeter, RealConfig().teleop, np.eye(3))
    arm, hand = np.zeros(7), np.ones(12)
    target = VRTarget(ActionResult(arm, hand), arm, np.zeros(3), hand)
    receipt = CommandSubmission(
        10, 50, RobotCommand(arm, hand), 50, stage="complete", arm_published_ns=20,
        hand_confirmed=True, hand_writes=[HandWrite(reply_ns=30, return_code=0)],
    )
    controller.commit(receipt, target)
    assert controller.ik_reference.submitted_ns == 20
    retargeter.commit.assert_called_once_with(hand, timestamp_ns=30, filter_state=None)


@pytest.fixture
def teleop(monkeypatch):
    clock = Mock(return_value=1_000_000_000)
    monkeypatch.setattr("time.monotonic_ns", clock)
    cfg = RealConfig(teleop=TeleopConfig(control_hz=20))
    channels = SensorChannels(mp.get_context("spawn"), vr=True)
    robot = Mock(hand_config=cfg.hand, hand_feedback_pending=False)
    mapper, retargeter = Mock(), Mock()
    quat = np.array([1., 0., 0., 0.])
    mapper.solver.workspace = np.tile([-1, 1], (3, 1))
    mapper.solver.compute_eef_pose_base.return_value = SimpleNamespace(p=np.zeros(3), q=quat)
    controller = VRController(mapper, retargeter, cfg.teleop, np.eye(3))
    action = ActionResult(np.zeros(7), np.ones(12))
    controller.compute_target = Mock(return_value=SimpleNamespace(action=action))
    controller.commit = Mock()
    loop = TeleopLoop(
        SessionState(), cfg, robot, control_dt_ns=cfg.teleop.validate(), task_label="test",
        sensors=SimpleNamespace(channels=channels), controller=controller, recording_dir=None,
        max_duration_s=None, keyboard=Mock(), audio=Mock(),
    )
    loop.episode_cancel_epoch = loop.runtime_state.motion.cancel_epoch
    loop.episode_vr_epoch = channels.vr_connection_epoch.value
    loop.last_command = loop.target_deadline_ns = loop.hold_reason = None
    recorder = loop.recording.recorder = EpisodeRecorder(".", control_hz=cfg.teleop.control_hz, hand=None)
    recorder.mark_gap = Mock(wraps=recorder.mark_gap)

    def submit(command, *, expires_ns, on_failure):
        now = clock()
        writes = [] if command.hand_qpos is None else [HandWrite(reply_ns=now + 2, return_code=0)]
        return CommandSubmission(
            now, expires_ns, command, expires_ns, stage="complete", arm_published_ns=now + 1,
            hand_confirmed=bool(writes), hand_writes=writes,
        )

    robot.send_action.side_effect = submit
    arm_vel = np.zeros(7)

    def read_state():
        now = clock()
        arm, hand = np.zeros(1, ARM_STATE_DTYPE), np.zeros(1, HAND_STATE_DTYPE)
        arm["timestamp_ns"] = hand["timestamp_ns"] = now
        arm["qvel"] = arm_vel
        hand["qpos"] = now / 1e10
        return RobotState(arm, hand)

    robot.read_state.side_effect = read_state

    def publish_vr():
        now = clock()
        channels.vr_ring.write(
            connection_epoch=channels.vr_connection_epoch.value, recv_ts_ns=now,
            wrist_recv_ts_ns=now, wrist_sequence_id=now, wrist_quat_wxyz=quat, wrist_pos=np.zeros(3),
            landmarks_recv_ts_ns=now, landmarks_sequence_id=now, landmarks=np.full((21, 3), now),
        )

    def tick():
        clock.return_value += loop.control_dt_ns
        publish_vr()
        loop.run_control_tick()

    return SimpleNamespace(loop=loop, robot=robot, tick=tick, clock=clock, recorder=recorder,
                           controller=controller, retargeter=retargeter, arm_vel=arm_vel,
                           channels=channels, publish_vr=publish_vr)


def assert_cancelled_without_submission(s, reason):
    assert s.loop.runtime_state.motion.stop_signal.is_set()
    assert s.loop.pending_termination_reason == "cancelled"
    assert s.loop.termination_details == [{"stage": "termination", "reason": reason}]
    s.robot.send_action.assert_not_called()
    s.controller.commit.assert_not_called()
    assert s.recorder.queue.empty()


def test_disconnect_after_observation_cannot_complete_recovery(teleop, monkeypatch):
    s = teleop
    s.robot.hand_feedback_pending = True
    s.tick()
    s.robot.hand_feedback_pending = False
    s.tick()  # Confirm the hand hold.
    s.robot.hold_hand.assert_called_once_with(check_abort=s.robot.check_motion_allowed)
    s.tick()  # Establish the first wrist sample after the hold.
    for _ in range(VR_RECOVERY_SAMPLES - 1):
        s.tick()
    assert s.loop.vr_recovery_samples == VR_RECOVERY_SAMPLES - 1
    previous = s.loop.previous_vr

    read = s.channels.vr_ring.read

    def read_then_disconnect():
        frame = read()
        s.channels.vr_connection_epoch.value += 1
        return frame

    monkeypatch.setattr(s.channels.vr_ring, "read", read_then_disconnect)
    s.tick()

    assert s.loop.vr_recovery_samples == VR_RECOVERY_SAMPLES - 1
    assert s.loop.previous_vr is previous
    assert s.controller.wrist is None
    s.controller.compute_target.assert_not_called()
    assert_cancelled_without_submission(s, "vr_disconnected")


@pytest.mark.parametrize("reason", ["vr_disconnected", "control_sources: arm_feedback_stale"])
def test_source_invalidated_during_target_computation_blocks_submission(teleop, reason):
    s = teleop
    s.tick()

    def compute_target(*args, **kwargs):
        if reason == "vr_disconnected":
            s.channels.vr_connection_epoch.value += 1
        else:
            s.clock.return_value += int(s.loop.runtime.arm.feedback_max_age_s * 1e9) + 1
        return s.controller.compute_target.return_value

    s.controller.compute_target.side_effect = compute_target
    s.tick()

    s.controller.compute_target.assert_called_once()
    assert_cancelled_without_submission(s, reason)


def test_old_epoch_observation_cannot_seed_a_new_episode(teleop):
    s = teleop
    s.publish_vr()
    s.channels.vr_connection_epoch.value += 1
    s.loop.episode_vr_epoch = s.channels.vr_connection_epoch.value
    s.loop.run_control_tick()

    assert s.loop.previous_vr is None
    assert s.controller.wrist is None
    s.controller.compute_target.assert_not_called()
    assert_cancelled_without_submission(s, "control_sources: vr_waiting_for_current_connection")


def test_disconnect_during_start_observation_reports_disconnect_at_timeout(teleop):
    s = teleop
    s.publish_vr()
    s.loop.keyboard.poll.return_value = ([], False)

    def disconnect():
        s.channels.vr_connection_epoch.value += 1
        s.clock.return_value += int(INITIAL_STATE_TIMEOUT_S * 1e9)

    s.robot.service_feedback.side_effect = disconnect
    assert not s.loop.wait_for_start_observation()
    assert_cancelled_without_submission(s, "vr_disconnected")


def test_new_episode_waits_for_a_frame_from_the_reconnected_vr(teleop, monkeypatch):
    s = teleop
    s.publish_vr()
    s.channels.vr_connection_epoch.value += 1
    s.loop.recording.recorder = None
    s.loop.keyboard.poll.return_value = ([], False)

    def publish_current_frame(delay):
        s.robot.prepare_streaming.assert_not_called()
        s.clock.return_value += int(delay * 1e9)
        s.publish_vr()

    monkeypatch.setattr("time.sleep", publish_current_frame)
    motion = s.loop.runtime_state.motion
    s.robot.prepare_streaming.side_effect = lambda *args, **kwargs: motion.stop_signal.clear()
    assert s.loop.start_episode(motion.cancel_epoch)
    s.robot.prepare_streaming.assert_called_once()
    s.loop.run_control_tick()
    assert s.loop.previous_vr["connection_epoch"] == s.channels.vr_connection_epoch.value
    s.robot.send_action.assert_not_called()
    s.tick()
    s.robot.send_action.assert_called_once()
    s.controller.commit.assert_called_once()


def test_teleop_records_fresh_times_for_resubmitted_target(teleop):
    s = teleop
    s.tick()
    s.tick()
    first_row, first, start, stamps = s.recorder.queue.get_nowait()
    assert start and first is s.robot.send_action.call_args.args[0]
    assert stamps == (first_row.control_timestamp_ns + 1, first_row.control_timestamp_ns + 2)

    s.controller.compute_target.return_value.action = ActionResult(None, None, "rejected")
    s.tick()
    row, repeated, start, stamps = s.recorder.queue.get_nowait()
    assert not start and repeated is first and repeated is s.robot.send_action.call_args.args[0]
    assert row is s.controller.compute_target.call_args.args[0]
    assert row.control_timestamp_ns > first_row.control_timestamp_ns
    assert stamps == (row.control_timestamp_ns + 1, row.control_timestamp_ns + 2)


def test_feedback_gap_brakes_before_next_slot_and_reanchors_from_measurements(teleop):
    s = teleop
    s.tick()
    s.tick()
    _, first, start, _ = s.recorder.queue.get_nowait()
    assert start and first.hand_qpos is not None
    original_wrist = s.controller.wrist
    s.robot.hand_feedback_pending = True
    s.clock.return_value += 1
    s.loop.run_control_tick()
    assert s.robot.send_action.call_args.args[0].arm_hold
    assert s.loop.target_deadline_ns == s.clock() + 250_000_000
    assert s.controller.wrist is None
    for _ in range(3):
        s.tick()
    assert all(call.args[0].arm_hold and call.args[0].hand_qpos is None
               for call in s.robot.send_action.call_args_list[1:])
    s.controller.compute_target.assert_called_once()
    s.robot.hold_hand.assert_not_called()
    s.recorder.mark_gap.assert_called_once()
    assert s.recorder.queue.empty()

    s.robot.hand_feedback_pending = False
    s.tick()
    s.robot.hold_hand.assert_called_once_with(check_abort=s.robot.check_motion_allowed)
    s.arm_vel[:] = 1
    for _ in range(VR_RECOVERY_SAMPLES + 1):
        s.tick()
    s.arm_vel[:] = 0
    for _ in range(VR_RECOVERY_SAMPLES - 1):
        s.tick()
    assert s.controller.wrist is None and s.recorder.queue.empty()
    s.controller.compute_target.assert_called_once()
    s.tick()
    row, resumed, start, _ = s.recorder.queue.get_nowait()
    assert start and resumed is s.loop.last_command
    assert s.controller.wrist is not None and s.controller.wrist is not original_wrist
    actual = s.retargeter.reset.call_args.kwargs["initial_qpos"]
    np.testing.assert_array_equal(actual, row.hand["qpos"][0])
    assert not np.array_equal(actual, first.hand_qpos)
    assert s.loop.vr_recovery_samples is None
    s.tick()
    assert not s.recorder.queue.get_nowait()[2] and s.recorder.queue.empty()
    s.recorder.mark_gap.assert_called_once()


@pytest.mark.parametrize("failure", ["ttl", "unconfirmed"])
def test_feedback_gap_before_first_target_keeps_existing_stop_rules(teleop, failure):
    s = teleop
    s.robot.hand_feedback_pending = True
    s.tick()
    s.robot.send_action.assert_not_called()
    s.robot.hold_hand.assert_not_called()
    if failure == "ttl":
        error = FeedbackUnavailable("current hand feedback unavailable/stale")
        s.robot.service_feedback.side_effect = error
        assert not s.loop.service_episode(0)
    else:
        error = HandCommandUnconfirmed("XHand write attempted; acknowledgement missed deadline")
        s.robot.hold_hand.side_effect = error
        s.robot.hand_feedback_pending = False
        s.tick()
        s.robot.hold_hand.assert_called_once()
    assert s.loop.runtime_state.motion.stop_signal.is_set()
    assert s.loop.termination_details[-1]["reason"] == str(error)
    s.controller.compute_target.assert_not_called()
    assert s.recorder.queue.empty()


@pytest.mark.parametrize("has_target", [False, True])
def test_wrist_jump_holds_an_established_grasp_or_measures_the_first_hold(teleop, monkeypatch, has_target):
    s = teleop
    s.tick()
    if has_target:
        s.tick()
    monkeypatch.setattr("dexmani_real.teleop.loop.vr_motion", lambda *args, **kwargs: (True, False, True))
    s.tick()
    hold = s.robot.send_action.call_args.args[0]
    assert hold.arm_hold and hold.hand_qpos is None
    assert s.controller.wrist is None and s.loop.vr_recovery_samples == 0
    if has_target:
        s.robot.hold_hand.assert_not_called()
    else:
        s.robot.hold_hand.assert_called_once_with(check_abort=s.robot.check_motion_allowed)
    assert s.loop.vr_hold_since_ns == s.clock()
