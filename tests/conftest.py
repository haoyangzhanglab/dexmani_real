import multiprocessing as mp
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.real import RealConfig
from dexmani_real.config.xarm7 import ArmConfig
from dexmani_real.config.xhand import HandConfig
from dexmani_real.robot.system import Robot
from dexmani_real.robot.xarm7 import process
from dexmani_real.robot.xarm7.driver import XArm7
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE, ArmChannels
from dexmani_real.robot.xarm7.trajectory import ArmTrajectory
from dexmani_real.robot.xarm7.worker import ArmController
from dexmani_real.robot.xhand import driver
from dexmani_real.robot.xhand.feedback import XHandState
from dexmani_real.runtime.state import SessionState


@pytest.fixture
def state():
    return SessionState()


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=1_000_000_000)
    monkeypatch.setattr(time, "monotonic_ns", lambda: clock.now)
    return clock


@pytest.fixture
def mailbox(state):
    return ArmChannels(mp.get_context("spawn"), stop_signal=state.motion.stop_signal, emergency_signal=state.motion.emergency_signal)


@pytest.fixture
def arm_owner(mailbox, clock):
    cfg = ArmConfig()
    driver = XArm7(cfg)
    driver.api = Mock(state=0, mode=1)
    driver.api.set_servo_angle_j.return_value = 0
    pipe = Mock()
    pipe.poll.return_value = False
    owner = ArmController(cfg, mailbox, pipe, driver)
    owner.status["timestamp_ns"] = clock.now
    owner.status["qpos"] = cfg.home_qpos
    owner.reference = ArmTrajectory(cfg, owner.status["qpos"], owner.status["qvel"])
    return owner


@pytest.fixture
def connected_robot(state, mailbox, clock, monkeypatch):
    """只替换设备 I/O，连接、首次反馈准入及保持标志由 Robot 建立。"""
    config = RealConfig()
    robot = Robot(config.arm, config.hand, motion=state.motion)
    feedback = np.zeros(1, dtype=ARM_STATE_DTYPE)
    feedback["timestamp_ns"] = clock.now
    arm = Mock(spec=process.ArmProcess, is_connected=True, stop_reason=None)
    arm.submit.side_effect = mailbox.publish_goal
    arm.snapshot.return_value = feedback
    hand = Mock(spec=driver.XHand, is_connected=True, consecutive_read_crc=0)
    hand.connect.return_value = XHandState(
        (robot.hand_lower + robot.hand_upper) / 2, None, None, clock.now, False, np.zeros(12, dtype=bool),
    )
    with monkeypatch.context() as devices:
        devices.setattr(process, "ArmProcess", Mock(return_value=arm))
        devices.setattr(driver, "XHand", Mock(return_value=hand))
        robot.connect()
    return robot


@pytest.fixture
def sdk_hand():
    hand = driver.XHand(HandConfig())
    hand.is_connected = True
    hand.control = Mock()
    hand.command = SimpleNamespace(finger_command=[SimpleNamespace() for _ in range(12)])
    return hand


@pytest.fixture
def episode_io(tmp_path, connected_robot, sdk_hand, clock):
    from dexmani_real.data.recorder import EpisodeRecorder
    from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
    from dexmani_real.runtime.observation import Observation

    robot = connected_robot
    robot.hand = sdk_hand
    sdk_hand.control.send_command.return_value = SimpleNamespace(error_code=0)
    feedback = robot.read_state()
    camera = CameraSnapshot("test", CameraIntrinsics(8, 6, 5, 5, 4, 3, "none", (0,) * 5), .00025, None)
    row = Observation(
        arm=feedback.arm, hand=feedback.hand,
        camera={"rgb": np.zeros((6, 8, 3), dtype=np.uint8), "depth": np.ones((6, 8), dtype=np.uint16),
                "ring_sequence": 1, "timestamp_ns": clock.now},
        vr={"connection_epoch": 1, "recv_ts_ns": clock.now, "sequence_id": 1, "wrist_pos": np.zeros(3),
            "wrist_quat_wxyz": np.array([1, 0, 0, 0]), "landmarks": np.zeros((21, 3))},
        point_cloud=None, control_timestamp_ns=clock.now, observation_timestamp_ns=clock.now,
    )
    recorder = EpisodeRecorder(tmp_path, control_hz=20, hand=sdk_hand)

    def start(source):
        recorder.start(task_label="test", collection_source=source, camera_snapshot=camera, effective_parameters={})
        return robot, row, recorder

    yield start
    recorder.finish(save=False, reason="test_cleanup")
