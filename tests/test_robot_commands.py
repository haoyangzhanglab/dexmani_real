"""命令接纳、设备副作用顺序与可观察的反馈状态。"""

import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.robot.commands import (
    CommandExpired,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    HandTargetRejected,
    OperationCancelled,
    PositionLimitError,
    RobotCommand,
    arm_reference_from_feedback,
    hand_reference_from_feedback,
)
from dexmani_real.robot.xhand.driver import COMMUNICATION_CRC_ERROR_CODE


def test_command_owns_targets_and_requires_unambiguous_arm_mode():
    values = np.zeros(7)
    command = RobotCommand(arm_qpos=values)
    values[0] = 1
    np.testing.assert_array_equal(command.arm_qpos, np.zeros(7))
    assert not command.arm_qpos.flags.writeable
    with pytest.raises(ValueError):
        RobotCommand()
    with pytest.raises(ValueError):
        RobotCommand(arm_qpos=values, arm_hold=True)


@pytest.mark.parametrize("actuator", ["arm", "hand"])
@pytest.mark.parametrize("invalid", ["shape", "nan", "inf", "below", "above"])
def test_invalid_combined_target_precedes_both_outputs(connected_robot, mailbox, actuator, invalid):
    robot = connected_robot
    arm = robot.arm_lower.copy()
    hand = robot.hand_upper.copy()
    target = arm if actuator == "arm" else hand
    if invalid == "shape":
        target.shape = (1, -1)
    elif invalid == "below":
        target[0] = np.nextafter(getattr(robot, actuator + "_lower")[0], -np.inf)
    elif invalid == "above":
        target[0] = np.nextafter(getattr(robot, actuator + "_upper")[0], np.inf)
    else:
        target[0] = float(invalid)
    with pytest.raises(ValueError):
        robot.send_action(RobotCommand(arm, hand), expires_ns=time.monotonic_ns() + 10**9)
    assert mailbox.take_goal() is None
    robot.hand.send_position.assert_not_called()
    event = robot.last_submission.failure_event()
    assert event["arm_status"] == "not_submitted" and event["outcome"] == "rejected_before_any_submission"
    assert event["hand_status"] == ("rejected_before_write" if actuator == "hand" else "not_attempted")
    json.dumps(event, allow_nan=False)



@pytest.mark.parametrize("reference,width,error", [
    (arm_reference_from_feedback, 7, PositionLimitError),
    (hand_reference_from_feedback, 12, HandTargetRejected),
])
def test_reference_roundoff_preserves_measurement(reference, width, error):
    lower, upper = np.zeros(width), np.ones(width)
    measured = upper + 1e-7
    np.testing.assert_array_equal(reference(measured, lower, upper), upper)
    np.testing.assert_array_equal(measured, upper + 1e-7)
    with pytest.raises(error):
        reference(upper + 1e-4, lower, upper)


def test_mailbox_overwrite_expiry_and_cancel(mailbox, monkeypatch):
    monkeypatch.setattr(time, "monotonic_ns", lambda: 100)
    first = RobotCommand(arm_qpos=np.zeros(7))
    second = RobotCommand(arm_qpos=np.ones(7))
    mailbox.publish_goal(first, expires_ns=101)
    mailbox.publish_goal(second, expires_ns=101)
    np.testing.assert_array_equal(mailbox.take_goal()["q_goal"], second.arm_qpos)
    assert mailbox.take_goal() is None
    with pytest.raises(CommandExpired):
        mailbox.publish_goal(first, expires_ns=100)
    mailbox.publish_goal(second, expires_ns=101)
    mailbox.stop.set()
    with pytest.raises(OperationCancelled):
        mailbox.publish_goal(first, expires_ns=101)
    mailbox.clear_goal(deadline_ns=101)
    mailbox.stop.clear()
    assert mailbox.take_goal() is None
    mailbox.emergency.set()
    with pytest.raises(OperationCancelled):
        mailbox.publish_goal(first, expires_ns=101)
    assert mailbox.take_goal() is None


@pytest.mark.parametrize("acquired,offset_ns", [(True, -1), (True, 0), (False, 0)])
def test_mailbox_contention_near_expiry(mailbox, clock, monkeypatch, acquired, offset_ns):
    deadline = clock.now + 1_000
    old = RobotCommand(arm_qpos=np.zeros(7))
    new = RobotCommand(arm_qpos=np.ones(7))
    mailbox.publish_goal(old, expires_ns=deadline)

    def wait_for_mailbox(*, timeout):
        assert timeout == (deadline - clock.now) / 1e9
        clock.now = deadline + offset_ns
        return acquired

    lock = Mock()
    lock.acquire.side_effect = wait_for_mailbox
    with monkeypatch.context() as patch:
        patch.setattr(mailbox, "goal_lock", lock)
        if offset_ns < 0:
            assert mailbox.publish_goal(new, expires_ns=deadline) == deadline - 1
        else:
            with pytest.raises(CommandExpired):
                mailbox.publish_goal(new, expires_ns=deadline)
    assert lock.release.call_count == int(acquired)
    np.testing.assert_array_equal(mailbox.take_goal()["q_goal"], new.arm_qpos if offset_ns < 0 else old.arm_qpos)


@pytest.mark.parametrize("already_held", [False, True], ids=["after_connect", "after_hold"])
@pytest.mark.parametrize("stage", ["before_hand_write", "unknown_hand_delivery", "after_hand_reply"])
def test_partial_submission_preserves_failure_and_stops(connected_robot, mailbox, stage, already_held):
    robot = connected_robot
    command = RobotCommand(robot.arm_lower, robot.hand_upper)
    assert robot.hand_stop_required
    if already_held:
        robot.hand.hold_feedback_max_age_s = robot.hand_config.feedback_max_age_s
        robot.hand.hold.return_value = True
        assert robot.hold_hand()
        assert not robot.hand_stop_required
    failures = {
        "before_hand_write": CommandExpired("deadline before write"),
        "unknown_hand_delivery": HandCommandUnconfirmed("write CRC"),
        "after_hand_reply": OSError("service failed after SDK reply"),
    }
    failure = failures[stage]

    def hand_send(target, **kwargs):
        goal = mailbox.take_goal()
        np.testing.assert_array_equal(goal["q_goal"], command.arm_qpos)
        np.testing.assert_array_equal(target, command.hand_qpos)
        if stage == "after_hand_reply":
            def service_failure():
                raise failure
            robot.check_services = service_failure
            return
        raise failure

    robot.hand.send_position.side_effect = hand_send
    with pytest.raises(type(failure)) as caught:
        robot.send_action(command, expires_ns=time.monotonic_ns() + 10**9)
    assert caught.value is failure
    assert mailbox.stop.is_set()
    assert robot.hand_feedback_pending == (stage == "unknown_hand_delivery")
    assert robot.hand_stop_required == (not already_held or stage != "before_hand_write")
    robot.hand.send_position.assert_called_once()


def test_cached_hand_timestamp_cannot_renew_command(connected_robot, mailbox, monkeypatch):
    robot = connected_robot
    stamp = int(robot.hand_feedback.snapshot()["timestamp_ns"][0])
    now = stamp + round(robot.hand_config.feedback_max_age_s * 1e9)
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    assert int(robot.hand_feedback.snapshot()["timestamp_ns"][0]) == stamp
    with pytest.raises(FeedbackUnavailable):
        robot.send_action(RobotCommand(robot.arm_lower, robot.hand_upper), expires_ns=now + 10**9)
    assert mailbox.take_goal() is None
    robot.hand.send_position.assert_not_called()


@pytest.mark.parametrize("stage", ["before_sdk", "cancel_during_prepare", "late_reply", "crc_retry"])
def test_hand_submission_deadline_after_arm_publication(connected_robot, mailbox, sdk_hand, clock, monkeypatch, stage):
    robot = connected_robot
    robot.hand = hand = sdk_hand
    if stage == "cancel_during_prepare":
        class Joint:
            def __setattr__(self, name, value):
                mailbox.stop.set()
                super().__setattr__(name, value)

        hand.command.finger_command[-1] = Joint()
    command = RobotCommand(robot.arm_lower, robot.hand_upper)
    deadline = clock.now + round(hand.cfg.crc_retry_interval_s * 1e9) + 1_000

    def publish(target, *, expires_ns):
        stamp = mailbox.publish_goal(target, expires_ns=expires_ns)
        if stage == "before_sdk":
            clock.now = deadline
        return stamp

    def sdk_write(device_id, payload):
        assert clock.now < deadline
        if stage == "late_reply":
            clock.now = deadline
            return SimpleNamespace(error_code=0)
        return SimpleNamespace(error_code=COMMUNICATION_CRC_ERROR_CODE)

    def retry_sleep(seconds):
        assert seconds == hand.cfg.crc_retry_interval_s
        clock.now = deadline + 1

    robot.arm.submit.side_effect = publish
    hand.control.send_command.side_effect = sdk_write
    monkeypatch.setattr(time, "sleep", retry_sleep)
    expected = {
        "before_sdk": CommandExpired,
        "cancel_during_prepare": OperationCancelled,
        "late_reply": HandCommandUnconfirmed,
        "crc_retry": HandCommandUnconfirmed,
    }[stage]
    with pytest.raises(expected):
        robot.send_action(command, expires_ns=deadline)

    assert mailbox.take_goal()["expires_ns"] == deadline
    assert mailbox.stop.is_set()
    assert robot.hand_feedback_pending == (stage != "before_sdk")
    assert hand.control.send_command.call_count == int(stage in {"late_reply", "crc_retry"})
    assert hand.crc_counts["unconfirmed_writes"] == int(stage in {"late_reply", "crc_retry"})
    if stage == "crc_retry":
        assert clock.now == deadline + 1
    with pytest.raises(OperationCancelled):
        robot.check_run()
    assert mailbox.stop.is_set()


def test_hand_crc_retry_can_confirm_before_original_deadline(sdk_hand, clock, monkeypatch):
    hand = sdk_hand
    target = np.array(hand.cfg.qpos_min_rad)
    interval_ns = round(hand.cfg.crc_retry_interval_s * 1e9)
    deadline = clock.now + interval_ns + 1
    calls = []

    def sdk_write(device_id, payload):
        np.testing.assert_array_equal([joint.position for joint in payload.finger_command], target)
        calls.append(clock.now)
        return SimpleNamespace(error_code=COMMUNICATION_CRC_ERROR_CODE if len(calls) == 1 else 0)

    monkeypatch.setattr(time, "sleep", lambda seconds: setattr(clock, "now", clock.now + round(seconds * 1e9)))
    hand.control.send_command.side_effect = sdk_write
    hand.send_position(target, tor_max=hand.cfg.tor_max, deadline_ns=deadline, check_abort=Mock())
    assert calls == [deadline - interval_ns - 1, deadline - 1]
    assert hand.crc_counts["write_recoveries"] == 1


@pytest.mark.parametrize("reply_offset_ns", [-1, 0])
def test_hand_hold_requires_timely_sdk_reply(sdk_hand, monkeypatch, reply_offset_ns):
    hand = sdk_hand
    stamp = now = 1_000_000_000
    deadline = stamp + int(hand.hold_feedback_max_age_s * 1e9)
    measured = (np.array(hand.cfg.qpos_min_rad) + hand.cfg.qpos_max_rad) / 2

    def sdk_write(device_id, command):
        nonlocal now
        np.testing.assert_array_equal([joint.position for joint in command.finger_command], measured)
        now = deadline + reply_offset_ns
        return SimpleNamespace(error_code=0)

    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    hand.control.send_command.side_effect = sdk_write
    if reply_offset_ns < 0:
        assert hand.hold(measured, timestamp_ns=stamp, tor_max=hand.cfg.tor_max)
    else:
        with pytest.raises(HandCommandUnconfirmed):
            hand.hold(measured, timestamp_ns=stamp, tor_max=hand.cfg.tor_max)
    hand.control.send_command.assert_called_once()
    hand.control.read_state.assert_not_called()


@pytest.mark.parametrize("device", ["arm", "hold", "hand"])
def test_single_actuator_submission(device, connected_robot, sdk_hand, clock):
    robot = connected_robot
    robot.hand = sdk_hand
    sdk_hand.control.send_command.return_value = SimpleNamespace(error_code=0)
    command = RobotCommand(
        arm_qpos=robot.arm_lower if device == "arm" else None, arm_hold=device == "hold",
        hand_qpos=robot.hand_upper if device == "hand" else None,
    )
    stamp = robot.send_action(command, expires_ns=clock.now + 1000)
    attempt = robot.last_submission
    assert attempt.outcome == "complete_submission"
    assert stamp == (None if device == "hand" else clock.now)
    assert attempt.arm_status == ("not_requested" if device == "hand" else "published_to_mailbox")
    assert attempt.hand_status == ("sdk_reply_received" if device == "hand" else "not_requested")
    assert sdk_hand.control.send_command.call_count == int(device == "hand")


def test_crc_then_sdk_exception_retains_both_attempts(connected_robot, sdk_hand, clock, monkeypatch):
    robot = connected_robot
    robot.hand = sdk_hand
    failure = OSError("second invocation lost")
    sdk_hand.control.send_command.side_effect = [SimpleNamespace(error_code=COMMUNICATION_CRC_ERROR_CODE), failure]
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    with pytest.raises(OSError) as caught:
        robot.send_action(RobotCommand(hand_qpos=robot.hand_upper), expires_ns=clock.now + 100_000_000)
    assert caught.value is failure
    first, second = robot.last_submission.hand_writes
    assert first.return_code == COMMUNICATION_CRC_ERROR_CODE and first.reply_ns == clock.now
    assert second.return_code is None and second.reply_ns is None
    assert robot.last_submission.outcome == "submission_unknown" and robot.hand_feedback_pending


def test_interrupt_during_mailbox_return_cannot_prove_rejection(connected_robot, mailbox, clock):
    robot = connected_robot

    def interrupt(command, *, expires_ns):
        mailbox.publish_goal(command, expires_ns=expires_ns)
        raise KeyboardInterrupt()

    robot.arm.submit.side_effect = interrupt
    with pytest.raises(KeyboardInterrupt):
        robot.send_action(RobotCommand(robot.arm_lower, robot.hand_upper), expires_ns=clock.now + 1000)
    assert mailbox.take_goal() is not None and mailbox.stop.is_set()
    attempt = robot.last_submission
    assert attempt.arm_status is None and attempt.arm_published_ns is None
    assert attempt.outcome == "submission_unknown" and attempt.hand_status == "not_attempted"


def test_optional_timing_error_preserves_original_submission_failure(connected_robot, sdk_hand, clock):
    robot = connected_robot
    robot.hand = sdk_hand
    robot.timing = Mock()
    robot.timing.add.side_effect = ValueError("trace failure")
    error = OSError("SDK unavailable")
    sdk_hand.control.send_command.side_effect = error
    with pytest.raises(OSError) as caught:
        robot.send_action(RobotCommand(robot.arm_lower, robot.hand_upper), expires_ns=clock.now + 1000)
    assert caught.value is error
    assert robot.last_submission.outcome == "submission_unknown"
    assert robot.last_submission.message == str(error) and robot.runtime_state.stop_signal.is_set()


def test_sdk_reply_on_time_but_confirmation_processing_late(connected_robot, sdk_hand, clock):
    from dexmani_real.robot.xhand.driver import OVERCURRENT_WARNING_CODE

    robot = connected_robot
    robot.hand = sdk_hand
    started = clock.now
    deadline = np.int64(started + 1000)
    events = []
    sdk_hand.control.send_command.return_value = SimpleNamespace(error_code=OVERCURRENT_WARNING_CODE, error_message="")
    sdk_hand.warn_overcurrent = lambda *_: setattr(clock, "now", deadline)
    with pytest.raises(HandCommandUnconfirmed, match="confirmation missed deadline"):
        robot.send_action(RobotCommand(hand_qpos=robot.hand_upper), expires_ns=deadline, on_failure=events.append)
    event, = events
    assert json.loads(json.dumps(event, allow_nan=False))["hand_deadline_ns"] == deadline
    assert event["hand_writes"] == [{"reply_ns": started, "return_code": OVERCURRENT_WARNING_CODE}]
    assert event["outcome"] == "submission_unknown"
    assert sdk_hand.crc_counts["unconfirmed_writes"] == 1
    assert robot.hand_feedback_pending and robot.runtime_state.stop_signal.is_set()


def test_interrupt_before_send_returns_records_current_attempt(connected_robot, sdk_hand, clock):
    robot = connected_robot
    robot.hand = sdk_hand
    sdk_hand.control.send_command.return_value = SimpleNamespace(error_code=0)
    events = []
    deadline = clock.now + 1000
    command = RobotCommand(robot.arm_lower, robot.hand_upper)
    robot.send_action(command, expires_ns=deadline, on_failure=events.append)
    assert not events

    def trace(event, **fields):
        if event == "arm_publish":
            raise KeyboardInterrupt()

    robot.timing = Mock()
    robot.timing.add.side_effect = trace
    with pytest.raises(KeyboardInterrupt):
        robot.send_action(command, expires_ns=deadline, on_failure=events.append)
    event, = events
    assert event["attempt_sequence"] == 2 and event["outcome"] == "partial_submission"
    assert event["arm_published_ns"] == clock.now and event["hand_status"] == "sdk_reply_received"
    assert event["exception_type"] == "KeyboardInterrupt" and robot.runtime_state.estop_request


def test_failure_sink_error_preserves_device_exception(connected_robot, sdk_hand, clock, caplog):
    robot = connected_robot
    robot.hand = sdk_hand
    error = OSError("SDK unavailable")
    sdk_hand.control.send_command.side_effect = error
    sink = Mock(side_effect=ValueError("capture failed"))
    with pytest.raises(OSError) as caught:
        robot.send_action(RobotCommand(hand_qpos=robot.hand_upper), expires_ns=clock.now + 1000, on_failure=sink)
    assert caught.value is error
    event, = sink.call_args.args
    assert event["outcome"] == "submission_unknown" and event["message"] == str(error)
    assert "capture failed" in caplog.text
    assert sdk_hand.crc_counts["unconfirmed_writes"] == 1
