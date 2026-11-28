from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.xarm7 import ArmConfig
from dexmani_real.config.xhand import HandConfig
from dexmani_real.robot.commands import HomeTimeout, RobotCommand, RobotError
from dexmani_real.robot.system import Robot
from dexmani_real.robot.xarm7 import process, protocol, worker
from dexmani_real.robot.xarm7.driver import SDK_STREAM_TIMEOUT_S, SDK_TIMEOUT_S, XArm7
from dexmani_real.robot.xarm7.protocol import STANDSTILL_DWELL_S, HomeRequest
from dexmani_real.runtime.state import SessionState


@pytest.mark.parametrize("stage,reason", [
    ("before_tick", b"command_expired"),
    ("sdk_setup", b"command_expired"),
    ("feedback", b"arm_feedback_expired"),
    ("cancel", b""),
])
def test_invalid_active_goal_stops_servo(arm_owner, mailbox, clock, stage, reason):
    sdk = arm_owner.driver.api
    arm_owner.timing = Mock()
    age_ns = int(arm_owner.cfg.feedback_max_age_s * 1e9)
    deadline = clock.now + (age_ns + 1 if stage == "feedback" else 1)
    mailbox.publish_goal(RobotCommand(arm_qpos=arm_owner.cfg.home_qpos), expires_ns=deadline)
    assert arm_owner.tick(clock.now) == clock.now

    def sdk_setup(timeout):
        if timeout == SDK_STREAM_TIMEOUT_S:
            if stage == "cancel":
                mailbox.stop.set()
            else:
                clock.now += age_ns if stage == "feedback" else 1

    if stage == "before_tick":
        clock.now = deadline
    else:
        sdk.set_timeout.side_effect = sdk_setup

    assert arm_owner.tick(clock.now) is None
    assert mailbox.stop_reason.value == reason
    assert arm_owner.active is None and arm_owner.reference is None
    assert mailbox.stop.is_set()
    sdk.set_servo_angle_j.assert_called_once()
    arm_owner.timing.record_servo.assert_called_once()
    assert sdk.set_timeout.call_args.args == (SDK_TIMEOUT_S,)


@pytest.mark.parametrize("expiry", ["operation", "point", None], ids=["operation", "point", "on_time"])
def test_home_servo_submission_window(arm_owner, clock, monkeypatch, expiry):
    owner = arm_owner
    sdk = owner.driver.api
    home = np.array(owner.cfg.home_qpos)
    owner.driver.prepare_motion = Mock()
    owner.driver.read = Mock(return_value=(home, np.zeros(7)))
    sdk.set_state.return_value = 0
    period_ns = round(1e9 / owner.cfg.servo_hz)
    start_ns = clock.now
    deadline = start_ns + (1 if expiry == "operation" else 10**9)

    def wait(seconds):
        clock.now += round(seconds * 1e9)

    def sdk_setup(timeout):
        if timeout == SDK_STREAM_TIMEOUT_S and expiry is not None:
            clock.now += 1 if expiry == "operation" else period_ns

    monkeypatch.setattr(owner.io.stop, "wait", wait)
    sdk.set_timeout.side_effect = sdk_setup
    error = owner.motion_operation(HomeRequest(deadline, np.stack([home, home]), None))

    if expiry is None:
        assert error is None
        assert sdk.set_servo_angle_j.call_count == 2
        assert clock.now >= start_ns + period_ns + round(STANDSTILL_DWELL_S * 1e9)
    else:
        assert isinstance(error, HomeTimeout)
        sdk.set_servo_angle_j.assert_not_called()
    assert owner.io.stop.is_set() and not owner.io.fault.value
    sdk.set_state.assert_called_once_with(4)


def test_servo_uses_controller_mode_after_sdk_setup(arm_owner, mailbox, clock):
    sdk = arm_owner.driver.api
    mailbox.publish_goal(RobotCommand(arm_hold=True), expires_ns=clock.now + 1)
    sdk.set_timeout.side_effect = lambda _: setattr(sdk, "mode", 0)
    with pytest.raises(RuntimeError, match="not in streaming state"):
        arm_owner.tick(clock.now)
    sdk.set_servo_angle_j.assert_not_called()
    assert sdk.set_timeout.call_args.args == (SDK_TIMEOUT_S,)


@pytest.fixture
def robot_with_mock_arm(monkeypatch):
    cfg = ArmConfig()
    state = SessionState()
    robot = Robot(cfg, HandConfig(enabled=False), motion=state.motion)
    robot.arm = arm = process.ArmProcess(cfg, motion=state.motion)
    robot.connected = True
    arm.process = Mock(pid=1, exitcode=None)
    arm.process.is_alive.return_value = True
    arm.io.ready.set()
    arm.io.device_claimed.set()

    def join(_timeout):
        assert arm.io.closing.is_set()
        arm.process.exitcode = 0
        arm.process.is_alive.return_value = False

    arm.process.join.side_effect = join
    driver = XArm7(cfg)
    driver.api = sdk = Mock()
    sdk.set_state.return_value = 0
    sdk.get_err_warn_code.return_value = 0, (0, 0)
    sdk.get_joint_states.return_value = 0, (np.zeros(7), np.zeros(7))
    owner = worker.ArmController(cfg, arm.io, arm.child_pipe, driver)

    clock = SimpleNamespace(now_ns=1_000_000_000)

    def advance(seconds):
        clock.now_ns += round(seconds * 1e9)

    mock_time = SimpleNamespace(
        monotonic_ns=lambda: clock.now_ns,
        monotonic=lambda: clock.now_ns / 1e9,
    )
    monkeypatch.setattr(worker, "time", mock_time)
    monkeypatch.setattr(process, "time", mock_time)
    monkeypatch.setattr(protocol, "time", mock_time)
    monkeypatch.setattr(process, "EXECUTOR_TIMEOUT_S", 0.5)
    monkeypatch.setattr(arm.io.closing, "wait", advance)

    def acknowledge_stop(_timeout):
        assert state.motion.stop_signal.is_set()
        if not arm.io.sdk_stop_handled.is_set():
            owner.stop()
        return arm.io.sdk_stop_handled.is_set()

    poll = arm.pipe.poll

    def run_owner(_timeout):
        if arm.child_pipe.poll():
            owner.operation(arm.child_pipe.recv())
        return poll(0)

    monkeypatch.setattr(arm.io.sdk_stop_handled, "wait", acknowledge_stop)
    monkeypatch.setattr(arm.pipe, "poll", run_owner)

    with arm.pipe, arm.child_pipe:
        yield robot, sdk, clock, advance


@pytest.mark.parametrize("motion", ["velocity", "position_drift"])
def test_sdk_stop_does_not_confirm_physical_stop(robot_with_mock_arm, monkeypatch, motion):
    robot, sdk, _, advance = robot_with_mock_arm

    def read(**_):
        qpos, qvel = np.zeros(7), np.zeros(7)
        if motion == "velocity":
            qvel[-1] = -2 * robot.arm_config.standstill_velocity_tolerance_rad_s
        else:
            qpos[-1] = (
                sdk.get_joint_states.call_count * robot.arm_config.standstill_position_tolerance_rad / 3
            )
        return 0, (qpos, qvel)

    sdk.get_joint_states.side_effect = read
    run_owner = robot.arm.pipe.poll
    reply_delayed = False

    def delayed_reply(timeout):
        nonlocal reply_delayed
        ready = run_owner(timeout)
        if ready and not reply_delayed:
            # Owner 用完采样预算，父进程在下一次轮询才收到回复。
            reply_delayed = True
            advance(timeout)
            return False
        return ready

    monkeypatch.setattr(robot.arm.pipe, "poll", delayed_reply)
    with pytest.raises(RobotError, match="physical stop unconfirmed.*deadline expired"):
        robot.stop()

    sdk.set_state.assert_called_once_with(4)
    assert robot.arm.io.sdk_stop_handled.is_set()
    assert robot.arm.io.closing.is_set()
    assert sdk.get_joint_states.call_count > 1
    assert not robot.arm.physical_stop_confirmed


def test_stop_confirms_dwell_with_fresh_feedback(robot_with_mock_arm):
    robot, sdk, clock, _ = robot_with_mock_arm
    samples = []

    def read(**_):
        sdk.set_state.assert_called_once_with(4)
        samples.append(clock.now_ns)
        qvel = np.full(7, robot.arm_config.standstill_velocity_tolerance_rad_s / 2)
        return 0, (np.zeros(7), qvel)

    sdk.get_joint_states.side_effect = read
    robot.stop()
    assert robot.arm.physical_stop_confirmed
    assert len(samples) > 2
    assert samples[-1] - samples[0] >= round(STANDSTILL_DWELL_S * 1e9)
    assert samples[-2] - samples[0] < round(STANDSTILL_DWELL_S * 1e9)

    previous_count = len(samples)
    robot.service_idle()
    assert len(samples) == previous_count
    robot.stop()
    assert len(samples) > previous_count

    arm = robot.arm
    arm.resume(robot.motion.cancel_epoch, deadline_ns=clock.now_ns + 1_000_000_000)
    assert not arm.physical_stop_confirmed


@pytest.mark.parametrize("delay_during_read", [True, False])
def test_physical_stop_rejects_stale_feedback(robot_with_mock_arm, monkeypatch, delay_during_read):
    robot, sdk, _, advance = robot_with_mock_arm
    max_age = robot.arm_config.feedback_max_age_s

    if delay_during_read:
        def read(**_):
            advance(max_age)
            return sdk.get_joint_states.return_value

        sdk.get_joint_states.side_effect = read
    else:
        monkeypatch.setattr(robot.arm.io.closing, "wait", lambda delay: advance(delay + max_age))

    with pytest.raises(RobotError, match="physical stop unconfirmed.*feedback"):
        robot.stop()

    assert not robot.arm.physical_stop_confirmed


def test_robot_stop_propagates_owner_stop_error(robot_with_mock_arm):
    robot, sdk, _, _ = robot_with_mock_arm
    sdk.set_state.return_value = 13

    with pytest.raises(RobotError, match="stop set_state.*SDK code 13"):
        robot.stop()

    sdk.get_joint_states.assert_not_called()
    assert not robot.arm.physical_stop_confirmed


def test_robot_stop_fails_on_missing_physical_stop_reply(robot_with_mock_arm, monkeypatch):
    robot, sdk, _, advance = robot_with_mock_arm

    def no_reply(timeout):
        advance(timeout)
        return False

    monkeypatch.setattr(robot.arm.pipe, "poll", no_reply)
    with pytest.raises(TimeoutError, match="arm physical stop unresolved"):
        robot.stop()

    sdk.set_state.assert_called_once_with(4)
    assert robot.arm.io.closing.is_set()
    assert not robot.arm.physical_stop_confirmed


def test_robot_stop_preserves_interrupt_during_owner_failure(robot_with_mock_arm, monkeypatch):
    robot, _, _, _ = robot_with_mock_arm

    def interrupted_reply(_timeout):
        robot.arm.io.fault.value = b"controller connection lost"
        raise KeyboardInterrupt

    monkeypatch.setattr(robot.arm.pipe, "poll", interrupted_reply)
    with pytest.raises(KeyboardInterrupt):
        robot.stop()

    assert robot.motion.estop_request
    assert robot.arm.io.closing.is_set()
    assert not robot.arm.physical_stop_confirmed


def test_close_reclaims_channels_and_propagates_disconnect_failure(robot_with_mock_arm):
    robot, sdk, _, _ = robot_with_mock_arm
    arm = robot.arm
    arm.io.disconnect_error.value = b"SDK disconnect failure"
    with pytest.raises(RobotError, match="SDK disconnect failure"):
        robot.close()
    sdk.set_state.assert_called_once_with(4)
    assert arm.physical_stop_confirmed
    assert arm.is_closed
    assert robot.arm is None


def test_resume_clears_old_publication_before_next_operation(robot_with_mock_arm):
    from dexmani_real.robot.commands import OperationCancelled, RobotCommand

    robot, _, clock, _ = robot_with_mock_arm
    arm = robot.arm
    state = robot.motion
    old_epoch = state.cancel_epoch
    arm.submit(RobotCommand(arm_hold=True), expires_ns=clock.now_ns + 10**9)
    state.request_stop()
    deadline = clock.now_ns + 10**9
    with pytest.raises(OperationCancelled):
        arm.resume(old_epoch, deadline_ns=deadline)
    assert state.stop_signal.is_set()
    arm.resume(state.cancel_epoch, deadline_ns=deadline)
    assert not state.stop_signal.is_set()
    assert arm.io.take_goal() is None


@pytest.mark.parametrize("operation", ["prepare", "home"])
def test_lifecycle_service_failure_while_waiting(robot_with_mock_arm, monkeypatch, operation):
    robot, _, clock, _ = robot_with_mock_arm
    arm = robot.arm
    error = OSError("service lost while request outstanding")

    def service():
        if arm.child_pipe.poll():
            raise error

    monkeypatch.setattr(arm.pipe, "poll", lambda _: False)
    with pytest.raises(OSError) as caught:
        if operation == "prepare":
            arm.prepare(robot.motion.cancel_epoch, service=service)
        else:
            arm.home(robot.motion.cancel_epoch, samples=np.zeros((2, 7)), hand_max_age_s=None,
                     deadline_ns=clock.now_ns + 10**9, service=service, abort=lambda: False)
    assert caught.value is error
    assert arm.child_pipe.poll() and arm.io.stop.is_set() and arm.io.closing.is_set()


@pytest.mark.parametrize("operation", ["prepare", "home"])
def test_cancel_consumes_late_lifecycle_reply(robot_with_mock_arm, monkeypatch, operation):
    from dexmani_real.robot.commands import OperationCancelled

    robot, _, clock, _ = robot_with_mock_arm
    arm = robot.arm
    epoch = robot.motion.cancel_epoch
    cancelled = False

    def service():
        nonlocal cancelled
        if not cancelled and arm.child_pipe.poll():
            arm.child_pipe.recv()
            robot.motion.request_stop()
            cancelled = True
        elif cancelled and not arm.io.sdk_stop_handled.is_set():
            arm.child_pipe.send(OperationCancelled("owner acknowledged cancellation"))
            arm.io.sdk_stop_handled.set()

    # Model the owner accepting the request and invalidating the previous stop acknowledgment.
    def reply_available():
        return type(arm.pipe).poll(arm.pipe, 0)

    def poll_reply(timeout):
        if arm.child_pipe.poll():
            arm.io.sdk_stop_handled.clear()
        return reply_available()

    monkeypatch.setattr(arm.pipe, "poll", poll_reply)
    with pytest.raises(OperationCancelled):
        if operation == "prepare":
            arm.prepare(epoch, service=service)
        else:
            arm.home(epoch, samples=np.zeros((2, 7)), hand_max_age_s=None, service=service,
                     abort=lambda: not robot.motion.operation_current(epoch), deadline_ns=clock.now_ns + 10**9)
    assert cancelled and not reply_available() and not arm.io.closing.is_set()
    assert arm.io.sdk_stop_handled.is_set()

    def acknowledge_next():
        if arm.child_pipe.poll():
            assert isinstance(arm.child_pipe.recv(), protocol.PrepareRequest)
            arm.child_pipe.send(None)

    arm.prepare(robot.motion.cancel_epoch, service=acknowledge_next)
    assert not reply_available() and not arm.child_pipe.poll()


def test_unconfirmed_arm_stop_takes_precedence_over_hand_cancellation(connected_robot):
    from dexmani_real.robot.commands import OperationCancelled

    robot = connected_robot
    robot.hold_hand = Mock(side_effect=OperationCancelled("hold cancelled"))
    error = RobotError("physical stop unresolved")
    robot.arm.wait_physical_stop.side_effect = error
    with pytest.raises(RobotError) as caught:
        robot.stop()
    assert caught.value is error
    assert robot.hand_stop_required and robot.motion.stop_signal.is_set()


@pytest.mark.parametrize("reason", ["self_collision", "environment_collision"])
def test_home_path_rejected_before_arm_execution(robot_with_mock_arm, reason):
    from dataclasses import replace

    from dexmani_real.config.control import StaticCollisionBox
    from dexmani_real.config.real import RealConfig
    from dexmani_real.robot.home import HomePathRejected, home_robot

    robot, _, _, _ = robot_with_mock_arm
    environment = replace(RealConfig().environment, table_plane_path=None)
    row = np.zeros(1, dtype=protocol.ARM_STATE_DTYPE)
    row["qpos"] = robot.arm_config.home_qpos
    if reason == "self_collision":
        row["qpos"][0, 1] = 1.21  # link5 intersects the base at the starting pose.
    else:
        # link7 intersects the box midway through a joint-1 sweep.
        row["qpos"][0, 0] = -1.5
        box = StaticCollisionBox(center_xyz_m=(0.2913, -0.2686, 0.1890), size_xyz_m=(0.025,) * 3)
        environment = replace(environment, static_boxes=(box,))

    def snapshot():
        import time
        row["timestamp_ns"] = time.monotonic_ns()
        return row

    robot.arm.snapshot = snapshot
    robot.arm.home = Mock()
    with pytest.raises(HomePathRejected, match=reason):
        home_robot(robot, environment=environment, cancel_epoch=robot.motion.cancel_epoch)
    robot.arm.home.assert_not_called()
    if reason == "environment_collision":
        model = robot.home_collision_model
        hand = robot.hand_config.home_qpos_rad
        assert model.rejection(row["qpos"][0], hand) is None
        assert model.rejection(robot.arm_config.home_qpos, hand) is None
    assert robot.arm.physical_stop_confirmed


def test_estop_racing_resume_survives_stop_clear(robot_with_mock_arm, monkeypatch):
    from threading import Thread

    robot, _, clock, _ = robot_with_mock_arm
    motion = robot.motion
    clear_stop = motion.stop_signal.clear
    emergency = Thread(target=motion.request_emergency_stop)

    def clear_during_estop():
        emergency.start()
        assert motion.emergency_signal.wait(1)
        clear_stop()

    monkeypatch.setattr(motion.stop_signal, "clear", clear_during_estop)
    robot.arm.resume(motion.cancel_epoch, deadline_ns=clock.now_ns + 10**9)
    emergency.join(1)
    assert not emergency.is_alive()
    assert motion.stop_signal.is_set() and motion.estop_request
    assert not motion.operation_current(motion.cancel_epoch)


def test_stop_service_failure_still_waits_for_standstill(connected_robot):
    robot = connected_robot
    failure = OSError("feedback service failed")
    completed = []

    def wait_for_stop(*, service):
        service()
        service()
        completed.append(True)

    robot.arm.wait_physical_stop.side_effect = wait_for_stop
    service = Mock(side_effect=failure)
    with pytest.raises(OSError) as caught:
        robot.stop(hold_hand=False, service=service)
    assert caught.value is failure and completed == [True]
    service.assert_called_once()


@pytest.mark.parametrize("stage", ["feedback", "servo"])
def test_owner_diagnostic_interrupt_preserves_sdk_error(arm_owner, mailbox, clock, stage):
    owner = arm_owner
    failure = OSError("SDK disconnected")
    owner.timing = Mock()
    if stage == "feedback":
        owner.timing.record_feedback.side_effect = KeyboardInterrupt()
        owner.driver.api.get_err_warn_code.return_value = 0, (0, 0)
        owner.driver.api.get_joint_states.side_effect = failure
        operation = owner.read_feedback
    else:
        owner.timing.record_servo.side_effect = KeyboardInterrupt()
        owner.driver.api.set_servo_angle_j.side_effect = failure
        mailbox.publish_goal(RobotCommand(arm_hold=True), expires_ns=clock.now + 1000)

        def operation():
            owner.tick(clock.now)

    with pytest.raises(OSError) as caught:
        operation()
    assert caught.value is failure and mailbox.emergency.is_set()


@pytest.mark.parametrize("at_home", [False, True])
def test_prepare_and_home_need_continuous_standstill_feedback(arm_owner, clock, monkeypatch, at_home):
    from dexmani_real.robot.commands import FeedbackUnavailable

    owner = arm_owner
    q = np.asarray(owner.cfg.home_qpos)
    owner.driver.read = Mock(return_value=(q, np.zeros(7)))
    owner.driver.prepare_motion = Mock()
    sdk = owner.driver.api
    sdk.set_state.return_value = 0
    deadline = clock.now + 10**9
    request = (HomeRequest(deadline, np.stack([q, q]), None) if at_home
               else protocol.PrepareRequest(deadline))

    def delayed_wait(seconds):
        # Keep the HOME servo schedule intact, then stall between two fresh dwell samples.
        if seconds >= 1 / owner.cfg.feedback_hz:
            seconds = STANDSTILL_DWELL_S + owner.cfg.feedback_max_age_s
        clock.now += round(seconds * 1e9)

    monkeypatch.setattr(owner.io.stop, "wait", delayed_wait)
    failure = owner.motion_operation(request)
    assert isinstance(failure, FeedbackUnavailable) and "feedback gap" in str(failure)
    assert owner.io.stop.is_set() and owner.reference is None
    sdk.set_state.assert_called_once_with(4)
    assert sdk.set_servo_angle_j.call_count == (2 if at_home else 0)


def test_close_rejects_expired_stop_observation_if_owner_has_exited(robot_with_mock_arm):
    robot, _, _, advance = robot_with_mock_arm
    arm = robot.arm
    robot.stop()
    advance(robot.arm_config.feedback_max_age_s)
    arm.io.closing.set()
    arm.process.is_alive.return_value = False
    arm.process.exitcode = 0

    with pytest.raises(RobotError, match="physical stop.*stale"):
        robot.close()
    assert arm.is_closed and robot.arm is None


def test_interrupted_feedback_query_invalidates_published_sample(arm_owner, mailbox, clock):
    owner = arm_owner
    owner.driver.read = Mock(side_effect=KeyboardInterrupt)
    assert owner.status["timestamp_ns"] == clock.now
    with pytest.raises(KeyboardInterrupt):
        owner.read_feedback()
    assert mailbox.read_status(timeout_s=0.1)["timestamp_ns"] == 0
