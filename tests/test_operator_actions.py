import logging
from dataclasses import replace
from unittest.mock import ANY, Mock

import pytest

from dexmani_real.config.real import RealConfig
from dexmani_real.deployment.dagger import DaggerPolicySession
from dexmani_real.deployment.preflight import resolve_deployment_config
from dexmani_real.deployment.session import PolicySession
from dexmani_real.robot.commands import (
    FeedbackUnavailable,
    HomeTimeout,
    OperationCancelled,
    RobotError,
)
from dexmani_real.robot.home import HomeConfigurationError, HomePathRejected
from dexmani_real.robot.model import ARM_DOF, HAND_DOF
from dexmani_real.robot.system import Robot
from dexmani_real.runtime import operator_actions
from dexmani_real.runtime.operator_actions import (
    OperatorActionResult,
    OperatorActions,
    OperatorActionStatus,
)
from dexmani_real.runtime.state import MotionAuthority, SessionState
from dexmani_real.teleop.keyboard import KeyboardTeleop
from dexmani_real.teleop.loop import TeleopLoop


@pytest.fixture
def runtime():
    return RealConfig()


@pytest.fixture
def robot(runtime):
    return Robot(runtime.arm, runtime.hand, motion=MotionAuthority())


@pytest.fixture
def actions(robot, runtime):
    return OperatorActions(robot, runtime.environment)


@pytest.fixture
def home(monkeypatch):
    routine = Mock()
    monkeypatch.setattr(operator_actions, "home_robot", routine)
    return routine


def test_home_delegates(actions, home, robot, runtime):
    poll = Mock()
    result = actions.home(7, poll_operator=poll)
    assert result == OperatorActionResult(OperatorActionStatus.COMPLETED)
    home.assert_called_once_with(robot, environment=runtime.environment, cancel_epoch=7, poll_operator=ANY)


@pytest.mark.parametrize("error_type", [HomeConfigurationError, HomePathRejected])
def test_home_rejection(actions, home, robot, error_type):
    error = home.side_effect = error_type("rejected")
    robot.check_health = Mock()
    assert actions.home(7) == OperatorActionResult(OperatorActionStatus.REJECTED, error)
    robot.check_health.assert_called_once_with()


@pytest.mark.parametrize("error_type", [FeedbackUnavailable, HomeTimeout])
def test_home_unavailable_leaves_recovery_to_caller(actions, home, robot, error_type):
    error = home.side_effect = error_type("feedback deadline")
    robot.check_health = Mock()
    poll = Mock()
    assert actions.home(7, poll_operator=poll) == OperatorActionResult(OperatorActionStatus.UNAVAILABLE, error)
    robot.check_health.assert_not_called()
    poll.assert_not_called()


@pytest.mark.parametrize("action", ["home", "calibrate_tactile"])
@pytest.mark.parametrize("revoked", [False, True])
def test_cancellation_without_poll_requires_revoked_authority(actions, home, robot, action, revoked):
    error = OperationCancelled("stopped")
    home.side_effect = error
    robot.calibrate_tactile = Mock(side_effect=error)
    epoch = robot.motion.cancel_epoch
    if revoked:
        robot.motion.request_stop()
    robot.check_health = Mock()
    if revoked:
        assert getattr(actions, action)(epoch) == OperatorActionResult(OperatorActionStatus.CANCELLED, error)
    else:
        with pytest.raises(OperationCancelled) as caught:
            getattr(actions, action)(epoch)
        assert caught.value is error
    robot.check_health.assert_called_once_with()


@pytest.mark.parametrize("action", ["home", "calibrate_tactile"])
@pytest.mark.parametrize(("replies", "revoked", "unhealthy"), [
    ((True,), False, False),
    ((True, False), False, False),
    ((False,), True, False),
    ((False,), False, False),
    ((True,), False, True),
], ids=["operator", "earlier_operator_request", "authority", "unexpected", "health_failure"])
def test_polled_cancellation(actions, home, robot, action, replies, revoked, unhealthy):
    poll = Mock(side_effect=replies)
    epoch = robot.motion.cancel_epoch
    cancelled = OperationCancelled("operation stopped")
    fault = RobotError("lost arm")
    robot.check_health = Mock(side_effect=fault if unhealthy else None)

    def interrupt(*args, poll_operator, **kwargs):
        for reply in replies:
            assert poll_operator() is reply
        if revoked:
            robot.motion.request_stop()
        raise cancelled

    home.side_effect = interrupt
    robot.calibrate_tactile = Mock(side_effect=interrupt)
    operation = getattr(actions, action)
    if unhealthy:
        with pytest.raises(RobotError) as caught:
            operation(epoch, poll_operator=poll)
        assert caught.value is fault
    elif any(replies) or revoked:
        result = operation(epoch, poll_operator=poll)
        assert result.status is OperatorActionStatus.CANCELLED and result.error is cancelled
    else:
        with pytest.raises(OperationCancelled) as caught:
            operation(epoch, poll_operator=poll)
        assert caught.value is cancelled
    assert poll.call_count == len(replies)
    robot.check_health.assert_called_once_with()


@pytest.mark.parametrize("error_type", [OperationCancelled, HomeConfigurationError, HomePathRejected])
def test_health_failure_takes_precedence(actions, home, robot, error_type):
    home.side_effect = error_type("operation ended")
    error = RobotError("lost arm")
    robot.check_health = Mock(side_effect=error)
    epoch = robot.motion.cancel_epoch
    robot.motion.request_stop()
    with pytest.raises(RobotError) as caught:
        actions.home(epoch)
    assert caught.value is error


@pytest.mark.parametrize("error_type", [RobotError, RuntimeError])
def test_home_unexpected_error_propagates(actions, home, error_type):
    error = home.side_effect = error_type("device failed")
    with pytest.raises(error_type) as caught:
        actions.home(7)
    assert caught.value is error


@pytest.mark.parametrize("value", [False, True])
def test_calibration_preserves_value(actions, robot, value):
    robot.calibrate_tactile = Mock(return_value=value)
    poll = Mock()
    assert actions.calibrate_tactile(7, poll_operator=poll) == OperatorActionResult(
        OperatorActionStatus.COMPLETED, value=value,
    )
    robot.calibrate_tactile.assert_called_once_with(no_contact=True, cancel_epoch=7, poll_operator=ANY)


def test_calibration_disabled(actions, robot):
    robot.hand_config = replace(robot.hand_config, enabled=False)
    robot.calibrate_tactile = Mock()
    assert actions.calibrate_tactile(7) == OperatorActionResult(OperatorActionStatus.UNSUPPORTED)
    robot.calibrate_tactile.assert_not_called()


def test_calibration_enabled_without_device(actions):
    with pytest.raises(RobotError, match="XHand unavailable"):
        actions.calibrate_tactile(7)


@pytest.fixture
def teleop_loop(runtime, robot):
    return TeleopLoop(
        SessionState(motion=robot.motion), runtime, robot, control_dt_ns=1, task_label=None,
        sensors=None, controller=None, recording_dir=None, max_duration_s=None,
        keyboard=Mock(), audio=Mock(),
    )


@pytest.mark.parametrize("interrupted", [False, True])
def test_teleop_home_unavailable_polls_terminal_keys(teleop_loop, runtime, robot, home, caplog, interrupted):
    epoch = robot.motion.cancel_epoch
    teleop_loop.keyboard.accept_operation.return_value = epoch
    # A terminal command may arrive while HOME finishes stopping.
    teleop_loop.keyboard.poll.side_effect = [([], False), (["s"] if interrupted else [], True), ([], True)]
    home.side_effect = FeedbackUnavailable("stale")
    with caplog.at_level(logging.INFO):
        assert teleop_loop.handle_operator_command("h")
    home.assert_called_once_with(robot, environment=runtime.environment, cancel_epoch=epoch,
                                 poll_operator=ANY)
    assert ("HOME cancelled: stale" if interrupted else "本次 HOME 未完成：stale") in caplog.messages
    teleop_loop.audio.play.assert_called_once_with("home")


@pytest.mark.parametrize(("error", "warning"), [
    (HomePathRejected("collision"), "机械臂 HOME 路径不可行（collision）。可使用 Jog 手动调整姿态后再次按 H。"),
    (HomeConfigurationError("configuration"), "本次 HOME 未完成：configuration"),
])
def test_teleop_home_rejection_guidance(teleop_loop, robot, home, caplog, error, warning):
    teleop_loop.keyboard.accept_operation.return_value = robot.motion.cancel_epoch
    teleop_loop.keyboard.poll.return_value = ([], True)
    home.side_effect = error
    with caplog.at_level(logging.WARNING):
        assert teleop_loop.handle_operator_command("h")
    assert caplog.messages == [warning]
    teleop_loop.audio.play.assert_called_once_with("home")
    assert robot.motion.accepts_operations and robot.motion.stop_signal.is_set()
    assert teleop_loop.episode_cancel_epoch is None


@pytest.mark.parametrize("interrupted", [False, True])
def test_policy_home_unavailable_checks_health_then_polls(runtime, home, caplog, interrupted):
    session = PolicySession(runtime, policy=None)
    robot = Robot(runtime.arm, runtime.hand, motion=session.runtime_state.motion)
    session.robot = robot
    session.operator_actions = OperatorActions(robot, runtime.environment)
    robot.check_health = Mock()

    def poll():
        robot.check_health.assert_called_once_with()
        if interrupted:
            robot.motion.request_stop()

    session.poll_operator = Mock(side_effect=poll)
    home.side_effect = FeedbackUnavailable("stale")
    session.keyboard.allow_start()
    with caplog.at_level(logging.INFO):
        assert session.handle_command_batch(["h"]) is None
    session.poll_operator.assert_called_once_with()
    assert ("回初始位已中断：stale" if interrupted else "本次 HOME 未完成：stale") in caplog.messages


@pytest.mark.parametrize("session_type", [PolicySession, DaggerPolicySession])
def test_policy_command_handler_ignores_disabled_tactile(runtime, session_type, caplog):
    runtime = replace(runtime, hand=replace(runtime.hand, enabled=False))
    session = session_type(runtime, policy=None)
    robot = Robot(runtime.arm, runtime.hand, motion=session.runtime_state.motion)
    session.robot = robot
    session.operator_actions = OperatorActions(robot, runtime.environment)
    session.keyboard.allow_start()
    with caplog.at_level(logging.INFO):
        assert session.handle_command_batch(["t"]) is None
    assert "T ignored: hand is disabled" in caplog.messages
    session.keyboard.allow_start()
    assert session.handle_command_batch(["b"]) == robot.motion.cancel_epoch


def test_policy_preflight_requires_xhand_for_deployment(runtime):
    runtime = replace(runtime, hand=replace(runtime.hand, enabled=False))
    info = Mock(
        action_mode="joint", control_action_dim=ARM_DOF + HAND_DOF, observation_fields=("joint_state",),
        control_dt_s=0.02, n_action_steps=1, future_steps=1,
    )
    with pytest.raises(ValueError, match="hand.enabled=true"):
        resolve_deployment_config(info, runtime)


@pytest.fixture
def keyboard_teleop(runtime, robot):
    keyboard = KeyboardTeleop(runtime)
    keyboard.motion = robot.motion
    keyboard.operator_actions = OperatorActions(robot, runtime.environment)
    keyboard.prepare_jog = Mock()
    keyboard.period_ns = 1_000_000
    return keyboard


@pytest.mark.parametrize("error_type", [FeedbackUnavailable, HomeTimeout, OperationCancelled])
def test_keyboard_home_propagates_failure_before_jog(keyboard_teleop, robot, home, error_type):
    error = error_type("HOME stopped")

    def fail(*args, **kwargs):
        robot.motion.request_stop()
        raise error

    home.side_effect = fail
    with pytest.raises(error_type) as caught:
        keyboard_teleop.run_home(robot.motion.cancel_epoch)
    assert caught.value is error
    keyboard_teleop.prepare_jog.assert_not_called()


@pytest.mark.parametrize("error", [None, HomeConfigurationError("configuration"), HomePathRejected("path")])
@pytest.mark.parametrize("revoked", [False, True])
def test_keyboard_home_resumes_jog_only_with_authority(keyboard_teleop, robot, home, error, revoked):
    epoch = robot.motion.cancel_epoch

    def finish(*args, **kwargs):
        if revoked:
            robot.motion.request_stop()
        if error is not None:
            raise error

    home.side_effect = finish
    keyboard_teleop.run_home(epoch)
    if revoked:
        keyboard_teleop.prepare_jog.assert_not_called()
    else:
        keyboard_teleop.prepare_jog.assert_called_once_with(epoch)
