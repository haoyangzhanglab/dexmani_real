import logging
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.control import StaticCollisionBox
from dexmani_real.config.real import RealConfig
from dexmani_real.control.collision import CollisionModel
from dexmani_real.robot.commands import (
    FeedbackUnavailable,
    OperationCancelled,
    RobotError,
)
from dexmani_real.robot.home import HomePathRejected, _plan_home
from dexmani_real.robot.system import Robot
from dexmani_real.robot.xarm7.protocol import (
    ARM_STATE_DTYPE,
    HOME_POSITION_TOLERANCE_RAD,
)
from dexmani_real.runtime.state import MotionAuthority
from dexmani_real.teleop.jog import KeyboardJog


def test_home_trajectory_checks_the_combined_robot_and_obstacles():
    cfg = RealConfig()
    goal = np.array(cfg.arm.home_qpos)
    start = goal.copy()
    start[0] += 0.02
    hand = cfg.hand.home_qpos_rad
    margin = cfg.arm.homing.collision_margin_m
    samples = _plan_home(cfg.arm, start, np.zeros(7), hand, CollisionModel(margin_m=margin), lambda: None)
    np.testing.assert_allclose(samples[[0, -1]], [start, goal])
    obstacle = StaticCollisionBox((0, 0, 0.3), (1, 1, 1))
    blocked = CollisionModel(static_boxes=(obstacle,), margin_m=margin)
    with pytest.raises(HomePathRejected, match="environment_collision"):
        _plan_home(cfg.arm, start, np.zeros(7), hand, blocked, lambda: None)


@pytest.fixture
def jog(monkeypatch):
    now = time.monotonic_ns()
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    cfg = RealConfig()
    cfg = replace(cfg, hand=replace(cfg.hand, enabled=False))
    session = KeyboardJog(cfg)
    session.motion = MotionAuthority()
    session.robot = Robot(cfg.arm, cfg.hand, motion=session.motion)
    session.jog = SimpleNamespace(ik_reference=object(), timing=None)
    session.period_ns = cfg.jog.validate()
    session.tick_due_ns = 0
    arm = Mock(is_connected=True)
    row = np.zeros(1, dtype=ARM_STATE_DTYPE)
    row["qpos"] = cfg.arm.home_qpos
    row["timestamp_ns"] = time.monotonic_ns()
    arm.snapshot.return_value = row
    arm.prepare.side_effect = lambda epoch, service: session.motion.stop_signal.clear()
    session.robot.connected = True
    session.robot.arm = arm
    session.robot.home_collision_model = Mock()
    session.robot.home_collision_model.rejection.return_value = None
    return session


@pytest.mark.parametrize("outcome", ["success", "path_rejected", "feedback_unavailable", "timeout", "bad_config"])
def test_jog_home_returns_to_hold(jog, outcome, caplog, monkeypatch):
    arm = jog.robot.arm
    if outcome == "success":
        goal = arm.snapshot.return_value
        start = goal.copy()
        start["qpos"][0, 0] += 2 * HOME_POSITION_TOLERANCE_RAD
        arm.snapshot.side_effect = [start, goal]
        jog.robot.home_collision_model = CollisionModel(margin_m=jog.runtime.arm.homing.collision_margin_m)
    elif outcome == "path_rejected":
        jog.robot.home_collision_model.rejection.return_value = "obstacle"
    elif outcome == "feedback_unavailable":
        arm.snapshot.return_value["timestamp_ns"] = 0
    elif outcome == "timeout":
        monkeypatch.setattr("dexmani_real.robot.home.ARM_HOME_TIMEOUT_S", 0)
    elif outcome == "bad_config":
        jog.robot.arm_config = replace(jog.runtime.arm, home_qpos=(0.0,))

    with caplog.at_level(logging.INFO):
        jog.run_home(jog.motion.cancel_epoch)

    # HOME confirms the initial and final stop before streaming resumes with a hold.
    calls = [call[0] for call in arm.method_calls if call[0] in {"wait_physical_stop", "home", "prepare", "submit"}]
    expected_home = ["home"] if outcome == "success" else []
    assert calls == ["wait_physical_stop", *expected_home, "wait_physical_stop", "prepare", "submit"]
    assert arm.submit.call_args.args[0].arm_hold
    assert jog.jog.ik_reference is None
    assert jog.tick_due_ns == time.monotonic_ns() + jog.period_ns
    assert ("HOME completed" in caplog.messages) == (outcome == "success")


@pytest.mark.parametrize("cancel", ["request_stop", "request_quit", "request_emergency_stop"])
def test_cancel_during_home_keeps_jog_stopped(jog, cancel):
    arm = jog.robot.arm

    def cancel_during_feedback():
        getattr(jog.motion, cancel)()
        return arm.snapshot.return_value

    arm.snapshot.side_effect = cancel_during_feedback
    jog.run_home(jog.motion.cancel_epoch)
    assert arm.wait_physical_stop.call_count == 2
    arm.home.assert_not_called()
    arm.prepare.assert_not_called()
    arm.submit.assert_not_called()
    assert jog.motion.stop_signal.is_set()
    assert jog.tick_due_ns == 0


def test_revoked_home_intent_does_not_touch_devices(jog):
    epoch = jog.motion.cancel_epoch
    jog.motion.request_stop()
    jog.run_home(epoch)
    assert not jog.robot.arm.method_calls
    assert jog.motion.stop_signal.is_set()
    assert jog.tick_due_ns == 0


def test_arm_motion_after_confirmed_stop_blocks_jog(jog):
    arm = jog.robot.arm
    arm.snapshot.return_value["qvel"] = 1.0
    with pytest.raises(OperationCancelled, match="arm moved after standstill"):
        jog.run_home(jog.motion.cancel_epoch)
    arm.prepare.assert_not_called()
    arm.submit.assert_not_called()
    assert jog.motion.stop_signal.is_set()


def test_unhealthy_device_after_recoverable_home_failure_blocks_jog(jog):
    arm = jog.robot.arm
    fault = RobotError("arm owner failed")

    def lose_feedback():
        arm.check_error.side_effect = fault
        raise FeedbackUnavailable("feedback unavailable")

    arm.snapshot.side_effect = lose_feedback
    with pytest.raises(RobotError) as error:
        jog.run_home(jog.motion.cancel_epoch)
    assert error.value is fault
    arm.prepare.assert_not_called()
    arm.submit.assert_not_called()
    assert jog.motion.stop_signal.is_set()


@pytest.mark.parametrize("failed_stop", ["initial", "final"])
def test_unconfirmed_home_stop_blocks_jog(jog, failed_stop):
    arm = jog.robot.arm
    fault = TimeoutError("physical stop unconfirmed")
    arm.wait_physical_stop.side_effect = [fault] if failed_stop == "initial" else [None, fault]
    jog.robot.home_collision_model.rejection.return_value = "obstacle"
    with pytest.raises(RobotError) as error:
        jog.run_home(jog.motion.cancel_epoch)
    assert error.value.__cause__ is fault
    arm.prepare.assert_not_called()
    arm.submit.assert_not_called()
    assert jog.motion.stop_signal.is_set()
