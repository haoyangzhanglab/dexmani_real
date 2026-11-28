"""无硬件验证映射、局部 IK、点动入口和连续参考轨迹。"""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.control import StaticCollisionBox
from dexmani_real.config.real import RealConfig
from dexmani_real.control.actions import ActionMapper
from dexmani_real.geometry.pose import Pose
from dexmani_real.robot.commands import HandTargetRejected, PositionLimitError
from dexmani_real.robot.xarm7.trajectory import ArmTrajectory
from dexmani_real.teleop.keyboard import CartesianJog


def mapper(cfg, mode):
    return ActionMapper.for_mode(mode, arm=cfg.arm, hand=cfg.hand, motion=cfg.motion, environment=cfg.environment)


def test_joint_mapping_limits():
    cfg = RealConfig()
    mapping = mapper(cfg, "joint")
    arm = np.array(cfg.arm.home_qpos)
    hand = cfg.hand.home_qpos_rad
    result = mapping.map_joint(arm, hand)
    np.testing.assert_array_equal(result.arm_qpos, arm)
    np.testing.assert_array_equal(result.hand_qpos, hand)
    arm[0] = cfg.arm.joint_limit_upper[0] + 1
    assert mapping.map_joint(arm, hand).arm_qpos[0] == cfg.arm.joint_limit_upper[0]
    with pytest.raises(HandTargetRejected):
        mapping.map_joint(arm, np.asarray(cfg.hand.qpos_max_rad) + 1)
    for invalid in (np.zeros(6), np.full(7, np.nan)):
        with pytest.raises(ValueError, match="finite"):
            mapping.map_joint(invalid, hand)


def test_eef_projection_and_step_bounds():
    cfg = RealConfig()
    q = np.array(cfg.arm.home_qpos)
    mapping = mapper(cfg, "eef")
    solver = mapping.solver
    current = solver.compute_eef_pose_base(q)
    target = Pose(current.p + [1, 0, 0], current.q)
    h = 0.01
    result = mapping.map_eef(target, cfg.hand.home_qpos_rad, (q, q, q, h))
    assert result.eef_pose.p[0] == cfg.environment.workspace.x_max
    assert np.max(np.abs(result.arm_qpos - q)) <= solver.speed * h + 1e-12
    actual = solver.compute_eef_pose_base(result.arm_qpos).p
    assert actual[0] > current.p[0]
    assert np.all(actual >= solver.workspace_with_tolerance[:, 0])
    assert np.all(actual <= solver.workspace_with_tolerance[:, 1])


def test_trajectory_replacement_and_braking():
    cfg = RealConfig().arm
    start = np.array(cfg.home_qpos)
    target = start.copy()
    target[0] += 1
    trajectory = ArmTrajectory(cfg, start, np.zeros(7))

    def step(goal):
        q = trajectory.step(goal)
        out = trajectory.output
        assert np.all(q >= cfg.joint_limit_lower) and np.all(q <= cfg.joint_limit_upper)
        assert np.max(np.abs(out.new_velocity)) <= cfg.max_joint_velocity_rad_per_s + 1e-10
        assert np.max(np.abs(out.new_acceleration)) <= cfg.max_joint_acceleration_rad_per_s2 + 1e-10
        for profile in out.trajectory.profiles[0]:
            assert np.max(np.abs(profile.j)) <= cfg.max_joint_jerk_rad_per_s3 + 1e-10
        return q

    for _ in range(12):
        before = step(target)
    assert start[0] < before[0] < target[0]
    target[0] = -1
    for _ in range(32):
        replaced = step(target)
    assert trajectory.output.new_velocity[0] < 0 and replaced[0] > target[0]
    for _ in range(100):
        held = step(None)
    assert target[0] < held[0] < replaced[0]
    np.testing.assert_allclose(trajectory.output.new_velocity, 0, atol=1e-12)
    np.testing.assert_allclose(step(None), held, atol=1e-12)


def test_legal_goal_with_out_of_bounds_braking_extremum():
    cfg = RealConfig().arm
    q = np.array(cfg.home_qpos)
    q[0] = cfg.joint_limit_upper[0] - 1e-5
    v = np.zeros(7)
    v[0] = 0.5
    trajectory = ArmTrajectory(cfg, q, v)
    with pytest.raises(PositionLimitError, match="extremum"):
        trajectory.step(np.array(cfg.home_qpos))


@pytest.mark.parametrize("calibration", [False, True])
def test_keyboard_and_camera_jog_submission(calibration, connected_robot, mailbox, monkeypatch, tmp_path):
    from dexmani_real.utils.camera_calibrate import interactive

    cfg = RealConfig()
    solver = mapper(cfg, "eef").solver
    jog = CartesianJog(solver, cfg.keyboard_teleop, solver.workspace.T)
    robot = connected_robot
    row = robot.read_state().arm.copy()
    row["qpos"] = cfg.arm.home_qpos
    robot.arm.snapshot.return_value = row
    if calibration:
        environment = replace(cfg.environment, static_boxes=(StaticCollisionBox(),))
        app = interactive.CameraCalibrator(replace(cfg, environment=environment), output_path=tmp_path / "unused")
        app.jog = jog
        # Stop at the first device boundary after installing the actual collision filter.
        monkeypatch.setattr(app.camera, "connect", Mock(side_effect=OSError("offline camera")))
        with pytest.raises(OSError, match="offline camera"):
            app.start()
    keys = Mock()
    keys.snapshot.return_value = {"w"}
    jog.step(robot, keys, cfg)
    goal = mailbox.take_goal()
    assert bool(goal["hold"]) == calibration
    if calibration:
        assert jog.rejection_reason is not None
        assert "environment_collision" in jog.rejection_reason
    else:
        assert not np.array_equal(goal["q_goal"], row["qpos"][0])
        assert jog.ik_reference is not None
        np.testing.assert_array_equal(jog.ik_reference.command, goal["q_goal"])
