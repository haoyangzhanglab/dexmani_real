from dataclasses import replace
from multiprocessing import get_context
from time import monotonic_ns
from types import SimpleNamespace

import numpy as np
import pytest

from dexmani_real.config.control import StaticCollisionBox
from dexmani_real.config.real import RealConfig
from dexmani_real.config.validation import validate_robot_config
from dexmani_real.robot.authority import MotionAuthority
from dexmani_real.robot.commands import CommandExpired, OperationCancelled, RobotCommand
from dexmani_real.robot.home import HomePathRejected, _plan_home
from dexmani_real.robot.model import (
    PositionLimitError,
    arm_reference_from_feedback,
    validate_arm_target,
)
from dexmani_real.robot.xarm7.protocol import ArmChannels
from dexmani_real.runtime.state import SessionState


def test_cancelled_generation_and_mailbox_deadlines():
    motion = MotionAuthority()
    session = SessionState(motion)
    io = ArmChannels(get_context("spawn"), stop_signal=motion.stop_signal, emergency_signal=motion.emergency_signal)
    epoch = motion.cancel_epoch
    command = RobotCommand(np.zeros(7))
    with pytest.raises(CommandExpired):
        io.publish_goal(command, expires_ns=monotonic_ns() - 1, publish_by_ns=monotonic_ns())
    assert io.take_goal() is None
    deadline = monotonic_ns() + 1_000_000_000
    io.publish_goal(command, expires_ns=deadline, publish_by_ns=deadline)
    np.testing.assert_array_equal(io.take_goal()["q_goal"], command.arm_qpos)
    motion.request_stop()
    assert not session.begin_trial(epoch)
    assert session.begin_trial(motion.cancel_epoch)
    assert session.admit_control(motion.cancel_epoch) is None
    with pytest.raises(OperationCancelled):
        io.publish_goal(command, expires_ns=deadline, publish_by_ns=deadline)
    motion.request_emergency_stop()
    assert not session.begin_trial(motion.cancel_epoch)


def test_feedback_roundoff_is_not_a_command_allowance():
    cfg = RealConfig().arm
    upper = np.array(cfg.joint_limit_upper)
    feedback = upper + 1e-7
    with pytest.raises(PositionLimitError):
        validate_arm_target(feedback, cfg.joint_limit_lower, upper)
    np.testing.assert_array_equal(arm_reference_from_feedback(feedback, cfg.joint_limit_lower, upper), upper)


@pytest.mark.parametrize("hand_enabled", [True, False])
@pytest.mark.parametrize("home, error", [
    ((200.0,) * 12, "position limits"),
    ((0.0,) * 11, "shape"),
    ((np.nan,) * 12, "non-finite"),
    ((np.inf,) * 12, "non-finite"),
])
def test_invalid_hand_home_rejected_including_fixed_collision_pose(hand_enabled, home, error):
    cfg = RealConfig()
    hand = replace(cfg.hand, enabled=hand_enabled, home_qpos_deg=home)
    with pytest.raises(ValueError, match=error):
        hand.validate()
    with pytest.raises(ValueError, match=error):
        validate_robot_config(replace(cfg, hand=hand))


@pytest.mark.parametrize("settings, error", [
    ({"home_qpos_deg": (0.0,) * 12}, "position limits"),  # 在额定范围内，但低于操作下限。
    ({"home_tolerance_deg": 0.0}, "home_tolerance_deg"),
    ({"home_tolerance_deg": np.inf}, "home_tolerance_deg"),
    ({"comm_type": "invalid"}, "comm_type"),
    ({"qpos_min_rad": ("0",) * 12}, "hand command limits"),
    ({"qpos_max_rad": (4.0,) * 12, "home_qpos_deg": (0.0,) * 12}, "rated device envelope"),
])
def test_hand_settings_checked_only_when_enabled(settings, error):
    cfg = RealConfig()
    hand = replace(cfg.hand, **settings)
    with pytest.raises(ValueError, match=error):
        hand.validate()
    with pytest.raises(ValueError, match=error):
        validate_robot_config(replace(cfg, hand=hand))

    hand = replace(hand, enabled=False)
    hand.validate()
    validate_robot_config(replace(cfg, hand=hand))


def test_xhand_diagnostic_checks_only_the_actions_it_will_run():
    from scripts.tools.control_xhand import action_sequence

    hand = RealConfig().hand
    for read_only in (True, False):
        with pytest.raises(ValueError, match="hand.enabled=False"):
            action_sequence(replace(hand, enabled=False), read_only=read_only)
        with pytest.raises(ValueError, match="home_tolerance_deg"):
            action_sequence(replace(hand, home_tolerance_deg=0), read_only=read_only)

    # HOME 仍在限位内，但 V 姿态的拇指目标超限。
    hand = replace(hand, qpos_max_rad=(np.deg2rad(31), *hand.qpos_max_rad[1:]))
    assert action_sequence(hand, read_only=True) == []
    with pytest.raises(ValueError, match="V: .*position limits"):
        action_sequence(hand)


def test_fixed_home_configuration_checked_before_connection():
    cfg = RealConfig()
    cfg.hand.validate()
    validate_robot_config(cfg)
    with pytest.raises(PositionLimitError):
        validate_robot_config(replace(cfg, arm=replace(cfg.arm, home_qpos=(8,) * 7)))
    box = StaticCollisionBox(size_xyz_m=(0.1, 0.0, 0.1))
    with pytest.raises(ValueError, match="size"):
        validate_robot_config(replace(cfg, environment=replace(cfg.environment, static_boxes=(box,))))


def test_home_rejects_collision_between_clear_endpoints():
    cfg = RealConfig()
    start = np.array(cfg.arm.home_qpos)
    start[0] += 0.2
    obstacle = SimpleNamespace(arm_radii=np.ones(7), rejection=lambda q, hand: "blocked" if 0.08 < q[0] < 0.12 else None)
    with pytest.raises(HomePathRejected, match="blocked"):
        _plan_home(cfg.arm, start, np.zeros(7), cfg.hand.home_qpos_rad, obstacle, lambda: None)


@pytest.mark.parametrize("interrupt", ["hand_moved", "pending_feedback"])
def test_arm_home_only_renews_the_collision_checked_hand_pose(monkeypatch, interrupt):
    from dexmani_real.robot import home
    from dexmani_real.robot.commands import FeedbackUnavailable
    from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
    from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE

    cfg = RealConfig()
    motion = MotionAuthority()
    hand = np.zeros(1, dtype=HAND_STATE_DTYPE)
    arm = np.zeros(1, dtype=ARM_STATE_DTYPE)
    hand["qpos"] = cfg.hand.home_qpos_rad
    arm["qpos"] = cfg.arm.home_qpos
    arm["qpos"][0, 0] += 0.2
    stamps = []
    stops = []

    def read_hand():
        hand["timestamp_ns"] = monotonic_ns()
        return hand

    def snapshot():
        arm["timestamp_ns"] = monotonic_ns()
        return arm

    def execute(epoch, *, service, **kwargs):
        motion.stop_signal.clear()
        service()
        if interrupt == "hand_moved":
            hand["qpos"][0, 0] += 2 * home.HAND_HOLD_TOLERANCE_RAD
        else:
            robot.hand_feedback_pending = True
        service()

    def stop(**kwargs):
        motion.stop_signal.set()
        stops.append(True)

    # 从手部已回位的交接边界进入真实的轨迹规划和执行服务。
    monkeypatch.setattr(home, "home_hand", lambda robot, check: cfg.hand.home_qpos_rad)
    robot = SimpleNamespace(
        arm_config=cfg.arm, hand_config=cfg.hand, motion=motion, stop=stop,
        read_hand=read_hand, hand_feedback_pending=False, service_feedback=lambda: None,
        arm=SimpleNamespace(snapshot=snapshot, home=execute, publish_home_hand_stamp=stamps.append),
        operation_cancelled=lambda epoch, poll: not motion.operation_current(epoch),
        home_collision_model=SimpleNamespace(arm_radii=np.ones(7), rejection=lambda q, hand: None),
    )
    with pytest.raises(FeedbackUnavailable, match="hand moved|feedback pending"):
        home.home_robot(robot, environment=cfg.environment, cancel_epoch=motion.cancel_epoch)
    assert len(stamps) == 1 and len(stops) == 2 and motion.stop_signal.is_set()


def test_combined_submission_rejects_invalid_hand_before_arm_and_preserves_unknown_write():
    from dexmani_real.robot.commands import HandCommandUnconfirmed, HandWrite
    from dexmani_real.robot.model import HandTargetRejected
    from dexmani_real.robot.system import Robot

    config = RealConfig()
    motion = MotionAuthority()
    robot = Robot(config.arm, config.hand, motion=motion)
    io = ArmChannels(get_context("spawn"), stop_signal=motion.stop_signal, emergency_signal=motion.emergency_signal)
    robot.arm = SimpleNamespace(is_connected=True, check_error=lambda: None, submit=io.publish_goal)

    def unconfirmed(target, *, writes, **kwargs):
        writes.append(HandWrite())
        raise HandCommandUnconfirmed("reply lost")

    robot.hand = SimpleNamespace(is_connected=True, check_error=lambda: None, submit=unconfirmed,
                                 feedback_timestamp_ns=monotonic_ns(), last_read_crc_ns=0)
    robot.connected = True
    failures = []
    deadline = monotonic_ns() + 1_000_000_000
    with pytest.raises(HandTargetRejected):
        robot.send_action(RobotCommand(config.arm.home_qpos, np.ones(12) * 4),
                          expires_ns=deadline, on_failure=failures.append)
    assert io.take_goal() is None
    assert failures[-1]["outcome"] == "rejected_before_any_submission"
    with pytest.raises(HandCommandUnconfirmed):
        robot.send_action(RobotCommand(config.arm.home_qpos, config.hand.home_qpos_rad),
                          expires_ns=deadline, on_failure=failures.append)
    assert failures[-1]["arm_published_ns"] == io.take_goal()["published_ns"]
    assert failures[-1]["hand_status"] == "write_attempted_unconfirmed"
    assert failures[-1]["outcome"] == "submission_unknown"
    assert motion.stop_signal.is_set() and robot.hand_feedback_pending
