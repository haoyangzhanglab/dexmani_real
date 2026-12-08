import numpy as np
import pytest

from dexmani_real.config.control import StaticCollisionBox
from dexmani_real.config.real import RealConfig
from dexmani_real.control.collision import CollisionModel
from dexmani_real.robot.home import HomePathRejected, _plan_home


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
