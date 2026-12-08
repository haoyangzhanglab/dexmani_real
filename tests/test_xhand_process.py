import os
import time
from unittest.mock import Mock, patch

import numpy as np
import pytest
from fake_xhand import fake_owner

from dexmani_real.config.xarm7 import ArmConfig
from dexmani_real.config.xhand import HandConfig
from dexmani_real.robot.commands import (
    CommandExpired,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    OperationCancelled,
    RobotCommand,
    RobotError,
)
from dexmani_real.robot.home import home_hand
from dexmani_real.robot.system import Robot
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.driver import COMMUNICATION_CRC_ERROR_CODE, XHandError
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.state import MotionAuthority
from dexmani_real.runtime.timing_analysis import summarize_control
from dexmani_real.runtime.trace import TeleopTiming, copy_samples


def after(seconds):
    return time.monotonic_ns() + int(seconds * 1e9)


def wait_for(predicate, timeout=1.0):
    until = after(timeout)
    while not predicate():
        assert time.monotonic_ns() < until, "fake SDK did not reach expected state"
        time.sleep(0.002)


@pytest.fixture
def session(request, tmp_path, monkeypatch):
    cfg = HandConfig(comm_type="ethercat", device_name="fake0", device_id=42, crc_retry_interval_s=0.025)
    motion = MotionAuthority()
    arm_cfg = ArmConfig()
    timing = TeleopTiming(tmp_path / "timing.json", mode="test", control_hz=30, arm=arm_cfg,
                          motion=Mock(ik_target_speed_deg_s=60))
    initial_mode, defer_crc = getattr(request, "param", (b"", True))
    robot = Robot(arm_cfg, cfg, motion=motion, timing=timing, defer_hand_crc=defer_crc,
                  hand_tactile_channels=("aggregate", "dense"))
    arm = Mock()
    arm.is_connected = True
    arm.stop_reason = None
    arm.submit.side_effect = lambda *args, **kwargs: time.monotonic_ns()

    def snapshot():
        frame = np.zeros(1, dtype=ARM_STATE_DTYPE)
        frame["timestamp_ns"] = time.monotonic_ns()
        return frame
    arm.snapshot.side_effect = snapshot
    monkeypatch.setattr("dexmani_real.robot.xhand.process.SHUTDOWN_TIMEOUT_S", 0.15)
    with fake_owner() as bus, patch("dexmani_real.robot.xarm7.process.ArmProcess", return_value=arm):
        bus.mode.value = initial_mode
        try:
            robot.connect()
            yield robot, bus, arm
        finally:
            bus.mode.value = b""
            if robot.hand is not None and not robot.hand.is_closed:
                robot.close()


def command(robot):
    return RobotCommand(robot.arm_config.home_qpos, robot.hand_config.home_qpos_rad)


def test_malformed_target_records_a_rejection_before_either_device(session):
    robot, bus, arm = session
    failures = []
    with pytest.raises(ValueError, match="finite"):
        robot.send_action(RobotCommand(np.full(7, np.nan), robot.hand_config.home_qpos_rad),
                          expires_ns=after(0.1), on_failure=failures.append)
    assert failures[0]["outcome"] == "rejected_before_any_submission"
    event = robot.timing.events[-1]
    assert event["event"] == "command_submit" and not event["accepted"]
    assert event["arm_published_ns"] is None
    arm.submit.assert_not_called()
    assert bus.writes.value == 0
    robot.timing.write()  # 非有限的请求不能破坏时序 JSON。


def test_submission_home_and_close(session):
    robot, bus, arm = session
    assert bus.pid.value == robot.hand.process.pid != os.getpid()
    assert robot.hand.ctx.get_start_method() == "spawn"
    before = time.monotonic_ns()
    target = command(robot)
    submission = robot.send_action(target, expires_ns=after(0.15))
    published = submission.arm_published_ns
    write, = submission.hand_writes
    assert submission.action_timing == (published, write.reply_ns)
    assert before <= published <= robot.hand.io.writes[0].started_ns <= write.reply_ns <= submission.hand_deadline_ns
    assert submission.outcome == "complete_submission" and submission.hand_confirmed and write.return_code == 0
    np.testing.assert_array_equal(bus.target, target.hand_qpos)
    assert tuple(bus.limits) == robot.hand_config.tor_max
    assert not robot.send_hand_home(
        target.hand_qpos, feedback_timestamp_ns=robot.hand.feedback_timestamp_ns,
        deadline_ns=after(0.1), check_abort=lambda: None,
    )
    assert max(bus.limits) == 150
    hand = robot.hand
    robot.close()
    assert robot.motion.stop_signal.is_set()
    arm.wait_physical_stop.assert_called_once()
    assert max(bus.limits) == 150 and bus.writes.value == 3 and bus.closes.value == 1
    assert hand.is_closed and robot.hand is None


@pytest.mark.parametrize("session", [(b"partial", True)], indirect=True)
def test_feedback_timestamps_units_validity_and_crc(session):
    robot, bus, _ = session
    initial = robot.read_hand()
    stamp = int(initial["timestamp_ns"][0])
    assert initial.dtype == HAND_STATE_DTYPE and not initial.flags.writeable
    assert initial["overcurrent"][0] and initial["overcurrent_joint_mask"][0, 7]
    assert np.isnan(initial["tactile_aggregate"][0, 4]).all()
    assert np.isnan(initial["tactile_dense"][0, 1]).all()
    np.testing.assert_array_equal(initial["tactile_dense_timestamp_ns"][0], [stamp, 0, stamp, stamp, 0])
    bus.mode.value = b""
    good = robot.hand.get_state()
    np.testing.assert_allclose(good["tactile_dense"][0, 1, 0], np.array([1, 2, 3]) / 255)
    bus.mode.value = b"partial"
    partial = robot.hand.get_state()[0]
    assert good["timestamp_ns"][0] <= partial["tactile_dense_timestamp_ns"][1] < partial["timestamp_ns"]
    assert partial["tactile_aggregate_timestamp_ns"][1] == partial["timestamp_ns"]
    np.testing.assert_array_equal(partial["tactile_dense"][1], good["tactile_dense"][0, 1])
    bus.mode.value = b"read_crc"
    wait_for(lambda: robot.hand.last_read_crc_ns > 0)
    last = robot.read_hand()
    sequence = robot.hand.io.feedback.latest_sequence
    assert robot.hand_feedback_pending
    assert robot.hand.get_state(retry_crc=False) is None
    assert robot.read_hand() is last and robot.hand.io.feedback.latest_sequence == sequence
    assert robot.hand.crc_counts["read_errors"] >= 2
    assert any(not sample["succeeded"] for sample in copy_samples(robot.timing.hand_feedback)["samples"])
    bus.mode.value = b""
    assert robot.hand.get_state() is not None
    assert robot.hand.crc_counts["read_recoveries"] == 1


def test_crc_retry_and_original_sdk_error(session):
    robot, bus, _ = session
    bus.mode.value = b"write_crc"
    receipt = robot.send_action(command(robot), expires_ns=after(0.16))
    writes = receipt.hand_writes
    assert [w.return_code for w in writes] == [COMMUNICATION_CRC_ERROR_CODE, 0]
    assert writes[1].reply_ns > writes[0].reply_ns
    assert receipt.action_timing[1] == writes[1].reply_ns
    assert robot.hand.crc_counts["write_recoveries"] == 1
    bus.mode.value = b"write_error"
    failures = []
    with pytest.raises(XHandError) as fault:
        robot.send_action(command(robot), expires_ns=after(0.15), on_failure=failures.append)
    failure, = failures
    assert (fault.value.operation, fault.value.code, fault.value.message) == ("send", 4243, "fake SDK code 4243")
    assert failure["hand_writes"][0]["return_code"] == 4243 and failure["hand_status"] == "write_attempted_unconfirmed"
    assert robot.hand_feedback_pending
    assert robot.hand.crc_counts["unconfirmed_writes"] == 1
    with pytest.raises(FeedbackUnavailable, match="unconfirmed submission"):
        robot.send_action(command(robot), expires_ns=after(0.15))
    fresh = robot.hand.get_state()
    assert fresh["timestamp_ns"][0] > robot._unconfirmed_hand_write_ns
    assert not robot.hand_feedback_pending and robot.motion.stop_signal.is_set()


def test_blocked_read_expires_queued_command_before_sdk_entry(session):
    robot, bus, arm = session
    bus.mode.value = b"read_block"
    wait_for(lambda: bus.blocked.value)
    started = time.monotonic()
    robot.service_feedback()
    assert time.monotonic() - started < 0.5
    assert robot.read_hand()["timestamp_ns"][0] < time.monotonic_ns()
    failures = []
    with pytest.raises(CommandExpired):
        robot.send_action(command(robot), expires_ns=after(0.045), on_failure=failures.append)
    failure, = failures
    assert not failure["hand_writes"] and bus.writes.value == 0
    assert failure["hand_status"] == "rejected_before_write"
    assert robot.motion.stop_signal.is_set()
    hand = robot.hand
    with pytest.raises(RobotError, match="unconfirmed"):
        robot.close()
    arm.wait_physical_stop.assert_called_once()
    assert hand.is_closed and robot.hand is None and bus.closes.value == 0


def test_stale_feedback_and_bounded_hold_refresh(session):
    robot, bus, _ = session
    bus.mode.value = b"read_block"
    wait_for(lambda: bus.blocked.value)
    stamp = int(robot.read_hand()["timestamp_ns"][0])
    wait_for(lambda: time.monotonic_ns() - stamp >= int(robot.hand_config.feedback_max_age_s * 1e9))
    with pytest.raises(FeedbackUnavailable, match="stale"):
        robot.service_feedback()
    assert robot.motion.stop_signal.is_set()
    with pytest.raises(TimeoutError, match="read"):
        robot.hold_hand()
    assert bus.writes.value == 0
    with pytest.raises(RobotError, match="unconfirmed"):
        robot.close()


@pytest.mark.parametrize("mode", [b"write_block", b"late"])
def test_unconfirmed_motion_never_consumes_a_late_reply(session, mode):
    robot, bus, arm = session
    hand = robot.hand
    bus.mode.value = mode
    failures = []
    started = time.monotonic()
    with pytest.raises(HandCommandUnconfirmed):
        robot.send_action(command(robot), expires_ns=after(0.055), on_failure=failures.append)
    assert time.monotonic() - started < 0.5
    assert robot.motion.stop_signal.is_set()
    failure, = failures
    assert failure["arm_status"] == "published_to_mailbox" and failure["outcome"] == "submission_unknown"
    assert failure["hand_writes"] == [{"return_code": None, "reply_ns": None}]
    assert failure["hand_status"] == "write_attempted_unconfirmed"
    stats = summarize_control(robot.timing.events, copy_samples(robot.timing.hand_feedback)["samples"])["hand_send"]
    assert stats["failed_samples"] == 1 and stats["max_ms"] is None
    with pytest.raises(RobotError):
        hand.send_position(
            command(robot).hand_qpos, tor_max=hand.cfg.tor_max,
            feedback_timestamp_ns=hand.feedback_timestamp_ns, deadline_ns=after(0.1),
        )
    with pytest.raises(RobotError, match="single-use"):
        hand.connect()
    assert hand.crc_counts["unconfirmed_writes"] == 1
    if mode == b"late":
        bus.mode.value = b""
        wait_for(lambda: hand.io.writes[0].reply_ns > 0)
        assert hand.io.writes[0].reply_ns > failure["hand_deadline_ns"]
        assert hand.io.writes[0].return_code == 0
        with pytest.raises(HandCommandUnconfirmed):
            robot.close()
    else:
        with pytest.raises(RobotError, match="unconfirmed"):
            robot.close()
    assert hand.is_closed and bus.writes.value == 1
    arm.wait_physical_stop.assert_called_once()


@pytest.mark.parametrize("session", [(b"wrong_id", True)], indirect=True)
def test_mismatched_ack_retires_owner(session):
    robot, _, _ = session
    failures = []
    with pytest.raises(HandCommandUnconfirmed, match="unexpected XHand reply") as mismatch:
        robot.send_action(command(robot), expires_ns=after(0.12), on_failure=failures.append)
    failure, = failures
    assert not robot.hand.is_connected and failure["hand_status"] == "write_attempted_unconfirmed"
    assert failure["hand_writes"][0]["return_code"] == 0
    with pytest.raises(RobotError) as retired:
        robot.check_health()
    assert retired.value.__cause__ is mismatch.value


@pytest.mark.parametrize("mode", [b"exit", b"read_error"])
def test_background_owner_failure_preserves_cause(session, mode):
    robot, bus, _ = session
    bus.mode.value = mode
    wait_for(lambda: not robot.hand.process.is_alive())
    if mode == b"read_error":
        with pytest.raises(XHandError) as exc:
            robot.service_feedback()
        assert exc.value.code == 4242 and exc.value.operation == "read"
        robot.close()
    else:
        with pytest.raises(RobotError, match="37"):
            robot.service_feedback()
        with pytest.raises(RobotError, match="37"):
            robot.close()
    assert robot.motion.stop_signal.is_set() and robot.hand is None


def test_calibration_and_cancelled_partial_reset(session):
    robot, bus, _ = session
    epoch = robot.motion.cancel_epoch
    before = time.monotonic_ns()
    assert robot.calibrate_tactile(no_contact=True, cancel_epoch=epoch)
    assert robot.motion.stop_signal.is_set() and bus.resets.value == 5
    assert robot.hand.tactile_calibration_metadata["calibrated"]
    frame = robot.read_hand()[0]
    stamps = frame["tactile_dense_timestamp_ns"]
    assert ((stamps == 0) | (stamps >= before)).all()
    assert np.isnan(frame["tactile_dense"][stamps == 0]).all()
    state = robot.hand.get_state()
    np.testing.assert_array_equal(state["tactile_aggregate"][0], np.zeros((5, 3)))
    bus.mode.value = b"slow_reset"

    def cancel_after_reset():
        if bus.resets.value <= 5:
            return False
        frame = robot.read_hand()[0]
        assert np.isnan(frame["tactile_dense"]).all() and not frame["tactile_dense_timestamp_ns"].any()
        return True

    with pytest.raises(OperationCancelled):
        robot.hand.reset_tactile_sensors(cancel_requested=cancel_after_reset)
    assert bus.resets.value == 6 and robot.hand.is_connected
    assert robot.hand.tactile_reset_metadata["hand_tactile_reset_result"] == {0x11: 0}
    assert not robot.hand.tactile_calibration_metadata["bias_applied"]


def _stationary_arm(cfg, io, pipe, deadline, timing=None):
    """Run the existing arm controller's real stop and observation paths."""
    import signal

    from dexmani_real.robot.xarm7.worker import ArmController

    signal.alarm(10)
    driver = Mock()
    driver.read.return_value = cfg.home_qpos, np.zeros(7)
    ArmController(cfg, io, pipe, driver, timing=timing).run(deadline)


def test_arm_owner_confirms_simulated_standstill_while_hand_is_blocked(monkeypatch):
    cfg = HandConfig(comm_type="ethercat", device_name="fake0", device_id=42)
    robot = Robot(ArmConfig(), cfg, motion=MotionAuthority())
    monkeypatch.setattr("dexmani_real.robot.xarm7.worker.run_arm", _stationary_arm)
    monkeypatch.setattr("dexmani_real.robot.xhand.process.SHUTDOWN_TIMEOUT_S", 0.15)
    with fake_owner() as bus:
        try:
            robot.connect()
            assert robot.arm.process.pid != robot.hand.process.pid
            bus.mode.value = b"write_block"
            with pytest.raises(HandCommandUnconfirmed):
                robot.send_action(RobotCommand(hand_qpos=cfg.home_qpos_rad), expires_ns=after(0.08))
            robot.arm.wait_physical_stop()
            assert robot.arm.physical_stop_confirmed and robot.hand.process.is_alive()
            assert bus.blocked.value and bus.closes.value == 0
            with pytest.raises(RobotError, match="disconnect unconfirmed"):
                robot.close()
        finally:
            bus.mode.value = b""
            robot.close()


def test_abort_during_inflight_write_preserves_timely_sdk_ack(session):
    robot, bus, _ = session
    bus.mode.value = b"write_block"
    hand = robot.hand

    def stop_during_write():
        if bus.blocked.value and bus.mode.value:
            with pytest.raises(RobotError, match="already in flight"):
                hand.send_position(
                    hand.cfg.home_qpos_rad, tor_max=hand.cfg.tor_max,
                    feedback_timestamp_ns=hand.feedback_timestamp_ns, deadline_ns=after(0.1),
                )
            robot.motion.request_stop()
            bus.mode.value = b""

    robot.check_services = stop_during_write
    failures = []
    with pytest.raises(OperationCancelled):
        robot.send_action(command(robot), expires_ns=after(0.15), on_failure=failures.append)
    failure, = failures
    assert failure["hand_status"] == "sdk_reply_received"
    assert failure["failure_stage"] == "runtime_postcheck" and failure["outcome"] == "complete_submission"
    assert bus.writes.value == 1


def test_due_feedback_progresses_under_continuous_submissions(session):
    robot, bus, _ = session
    initial = robot.hand.io.feedback.latest_sequence
    target = RobotCommand(hand_qpos=robot.hand_config.home_qpos_rad)
    until = after(0.18)
    while time.monotonic_ns() < until:
        robot.service_feedback()
        robot.send_action(target, expires_ns=after(0.12))
    assert bus.writes.value > 2
    assert robot.hand.io.feedback.latest_sequence >= initial + 3
    assert robot.timing.write().is_file()


def test_worker_checks_queued_deadline_without_parent_revocation(session):
    robot, bus, _ = session
    hand = robot.hand
    bus.mode.value = b"read_block"
    wait_for(lambda: bus.blocked.value)
    deadline = after(0.02)
    hand.pipe.send((91, "send_position", deadline, {"target": hand.cfg.home_qpos_rad, "tor_max": hand.cfg.tor_max,
                                                    "feedback_timestamp_ns": hand.feedback_timestamp_ns}))
    wait_for(lambda: time.monotonic_ns() >= deadline)
    bus.mode.value = b""
    assert hand.pipe.poll(1)
    request_id, _, error, _ = hand.pipe.recv()
    assert request_id == 91 and isinstance(error, CommandExpired)
    assert not hand.io.writes[0].started_ns and bus.writes.value == 0


def test_first_read_hang_times_out_and_sigkill_reaps_owner(monkeypatch):
    from dexmani_real.robot.xhand.process import XHandProcess

    cfg = HandConfig(comm_type="ethercat", device_name="fake0", device_id=42)
    hand = XHandProcess(cfg)
    monkeypatch.setattr("dexmani_real.robot.xhand.process.STARTUP_TIMEOUT_S", 1.2)
    monkeypatch.setattr("dexmani_real.robot.xhand.process.SHUTDOWN_TIMEOUT_S", 0.12)
    with fake_owner() as bus:
        bus.mode.value = b"ignore_term"
        try:
            with pytest.raises(TimeoutError, match="connect"):
                hand.connect()
            assert bus.blocked.value and not hand.is_connected
            with pytest.raises(RobotError, match=r"\(-9\).*disconnect unconfirmed"):
                hand.disconnect()
            assert hand.is_closed and bus.closes.value == 0
        finally:
            bus.mode.value = b""
            hand.disconnect()


def test_owner_dies_inside_send(session):
    robot, bus, arm = session
    bus.mode.value = b"write_exit"
    failures = []
    with pytest.raises(HandCommandUnconfirmed, match="owner exited"):
        robot.send_action(command(robot), expires_ns=after(0.15), on_failure=failures.append)
    failure, = failures
    assert failure["hand_status"] == "write_attempted_unconfirmed"
    assert robot.motion.stop_signal.is_set()
    with pytest.raises(RobotError, match="38"):
        robot.close()
    arm.wait_physical_stop.assert_called_once()


def test_oversized_request_cannot_block_sending_to_stalled_reader(session):
    robot, bus, _ = session
    bus.mode.value = b"read_block"
    wait_for(lambda: bus.blocked.value)
    with pytest.raises(ValueError, match="payload"):
        robot.hand.send_position(np.zeros(200_000), tor_max=robot.hand_config.tor_max,
                                 feedback_timestamp_ns=robot.hand.feedback_timestamp_ns, deadline_ns=after(0.1))
    assert robot.hand.is_connected and bus.writes.value == 0


@pytest.mark.parametrize("session", [(b"", True), (b"", False)], indirect=True)
def test_periodic_crc_retry_policy(session):
    robot, bus, _ = session
    bus.mode.value = b"read_crc_once"
    wait_for(lambda: robot.hand.crc_counts["read_recoveries"] == 1)
    reads = copy_samples(robot.timing.hand_feedback)["samples"]
    assert sum(not row["succeeded"] for row in reads) == int(robot.defer_hand_crc)
    assert robot.hand.crc_counts["read_errors"] == 1


@pytest.mark.parametrize("emergency", [False, True])
def test_running_hold_observes_shared_stop_and_cleanup_hold_is_allowed(session, emergency):
    robot, bus, _ = session
    if emergency:
        robot.motion.request_emergency_stop()
    else:
        robot.motion.request_stop()
    with pytest.raises(OperationCancelled):
        robot.hold_hand(check_abort=lambda: None)
    assert bus.writes.value == 0 and robot.hand.crc_counts["unconfirmed_writes"] == 0
    assert robot.hold_hand() and bus.writes.value == 1


def test_submission_keeps_deadline_of_consumed_feedback(session):
    robot, bus, arm = session
    stamp = int(robot.read_hand()["timestamp_ns"][0])
    age = int(robot.hand_config.feedback_max_age_s * 1e9)
    wait_for(lambda: time.monotonic_ns() >= stamp + age)
    assert robot.hand.io.feedback.latest_sequence > 1
    with pytest.raises(FeedbackUnavailable, match="stale"):
        robot.send_action(command(robot), expires_ns=after(0.15))
    assert not arm.submit.called and bus.writes.value == 0 and robot.motion.stop_signal.is_set()


def test_home_waits_for_measured_standstill_during_ordinary_stop(session):
    robot, bus, _ = session
    robot.motion.request_stop()
    np.testing.assert_allclose(home_hand(robot, lambda: None), robot.hand_config.home_qpos_rad)
    assert bus.writes.value >= 1 and max(bus.limits) == 150


def test_explicit_reads_do_not_postpone_periodic_feedback(session):
    robot, _, _ = session
    hand = robot.hand
    for _ in range(4):
        assert hand.get_state() is not None
    sequence = hand.io.feedback.latest_sequence
    wait_for(lambda: hand.io.feedback.latest_sequence > sequence, timeout=0.1)


def test_pending_requires_new_measured_frame_before_hand_hold(session):
    robot, bus, arm = session
    bus.mode.value = b"read_crc"
    wait_for(lambda: robot.hand.last_read_crc_ns > 0)
    assert robot.hand_feedback_pending
    with pytest.raises(FeedbackUnavailable):
        robot.send_action(command(robot), expires_ns=after(0.15))
    assert not arm.submit.called and bus.writes.value == 0
    robot.send_action(RobotCommand(arm_hold=True), expires_ns=after(0.15))
    assert arm.submit.call_args.args[0].arm_hold and bus.writes.value == 0
    bus.mode.value = b""
    wait_for(lambda: robot.hand.crc_counts["read_recoveries"] == 1)
    assert robot.hand_feedback_pending  # Parent still holds the pre-CRC frame.
    def consumed_recovery():
        robot.service_feedback()
        return not robot.hand_feedback_pending

    wait_for(consumed_recovery)
    assert robot.hold_hand(check_abort=robot.check_motion_allowed)
    np.testing.assert_allclose(bus.target, robot.read_hand()["qpos"][0])


def test_arm_lease_does_not_extend_mailbox_publication_or_hand_write(session):
    import multiprocessing as mp

    from dexmani_real.robot.xarm7.protocol import ArmChannels

    robot, bus, arm = session
    ctx = mp.get_context("spawn")
    io = ArmChannels(ctx, stop_signal=ctx.Event(), emergency_signal=ctx.Event())
    arm.submit.side_effect = io.publish_goal
    deadline, lease = after(0.1), after(0.6)
    receipt = robot.send_action(command(robot), expires_ns=deadline, arm_expires_ns=lease)
    assert io.take_goal()["expires_ns"] == lease
    assert receipt.hand_deadline_ns <= deadline
    with pytest.raises(CommandExpired):
        robot.send_action(command(robot), expires_ns=time.monotonic_ns(), arm_expires_ns=lease)
    assert io.take_goal() is None and bus.writes.value == 1


def test_crc_between_parent_polls_invalidates_consumed_frame(session):
    robot, bus, arm = session
    bus.mode.value = b"read_crc_once"
    wait_for(lambda: robot.hand.crc_counts["read_recoveries"] == 1)
    # No parent read or pending check took place during the failed query.
    with pytest.raises(FeedbackUnavailable):
        robot.send_action(command(robot), expires_ns=after(0.15))
    assert not arm.submit.called and bus.writes.value == 0
    robot.hand.get_state()
    assert not robot.hand_feedback_pending


@pytest.mark.parametrize("consume_recovery", [False, True])
def test_crc_recovers_between_parent_validation_and_hand_submission(session, consume_recovery):
    robot, bus, _ = session
    hand = robot.hand
    stamp = hand.feedback_timestamp_ns

    def recover_after_validation():
        robot.check_services = None
        # A synchronous read RPC orders the CRC and its retry before the write RPC.
        bus.mode.value = b"read_crc_once"
        assert hand._rpc("read", after(0.15), retry_crc=True) is not None
        assert hand.io.crc.consecutive_read_crc == 0 and hand.last_read_crc_ns > stamp
        if consume_recovery:
            robot.read_hand()

    robot.check_services = recover_after_validation
    failures = []
    with pytest.raises(FeedbackUnavailable, match="read CRC"):
        robot.send_action(command(robot), expires_ns=after(1), on_failure=failures.append)
    failure, = failures
    assert failure["hand_feedback_timestamp_ns"] == stamp
    assert failure["hand_deadline_ns"] == stamp + int(robot.hand_config.feedback_max_age_s * 1e9)
    assert failure["outcome"] == "partial_submission" and failure["hand_writes"] == []
    assert bus.writes.value == 0
    assert robot.hand_feedback_pending == (not consume_recovery)
    assert robot.motion.stop_signal.is_set()


def test_stale_hold_is_rejected_even_after_parent_consumes_recovery(session):
    robot, bus, _ = session
    hand = robot.hand
    old = robot.read_hand()[0]
    bus.mode.value = b"read_crc_once"
    fresh = hand.get_state()[0]
    assert old["timestamp_ns"] <= hand.last_read_crc_ns < fresh["timestamp_ns"]
    with pytest.raises(FeedbackUnavailable, match="HOME"):
        robot.send_hand_home(hand.cfg.home_qpos_rad, feedback_timestamp_ns=int(old["timestamp_ns"]),
                             deadline_ns=after(0.1), check_abort=lambda: None)
    with pytest.raises(FeedbackUnavailable, match="read CRC"):
        hand.hold(old, tor_max=hand.cfg.tor_max)
    assert bus.writes.value == 0
    assert robot.hold_hand()
    robot.send_action(command(robot), expires_ns=after(0.15))
    assert bus.writes.value == 2
