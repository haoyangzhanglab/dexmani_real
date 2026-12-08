import multiprocessing as mp
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.perception import PointCloudConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.config.sensor import CameraConfig
from dexmani_real.deployment.rollout import Rollout
from dexmani_real.deployment.session import PolicySession
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.ipc.sensors import SensorChannels
from dexmani_real.perception.worker import run_pointcloud_worker
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.lifecycle import SensorWorkers
from dexmani_real.runtime.observation import (
    ObservationNeeds,
    check_observation,
    read_observation,
)


def camera_snapshot():
    color = CameraIntrinsics(4, 4, 2, 2, 1.5, 1.5, "none", (0,) * 5)
    return CameraSnapshot("fake", color, 0.001, np.eye(4))


@dataclass
class PolicyInfo:
    observation_fields: tuple
    action_mode: str = "joint"
    control_action_dim: int = 19
    control_dt_s: float = 0.05
    future_steps: int = 8
    n_action_steps: int = 4
    checkpoint_path: str = "fake"
    weights: str = "raw"
    inference_steps: int = 1
    data_processing: dict | None = None
    supports_rtc: bool = True


@pytest.mark.parametrize("extra,camera", [
    ((), False), (("finger_tactile_force",), False), (("taxel_tactile_force",), False),
    (("rgb",), True), (("point_cloud",), True), (("camera_intrinsic", "camera_extrinsic"), True),
])
def test_session_starts_requested_devices_and_builds_history(monkeypatch, extra, camera):
    fields = ("joint_state", *extra)
    runtime = RealConfig(camera=CameraConfig(width=4, height=4), pointcloud=PointCloudConfig(remove_table=False))
    session = PolicySession(runtime, None)
    monkeypatch.setitem(sys.modules, "dexmani_policy.deployment", SimpleNamespace(load_policy=Mock()))
    monkeypatch.setattr("dexmani_real.deployment.session.wait_for_model", lambda *a, **kw: PolicyInfo(fields))
    monkeypatch.setattr("dexmani_real.deployment.session.PolicyWorker", Mock())
    monkeypatch.setattr("dexmani_real.deployment.session.Robot", Mock())
    session.keyboard = Mock()
    session.sensors = Mock()
    session.sensors.start_camera.return_value = camera_snapshot()
    session.prepare_resources()
    assert (session.sensors.channels is not None) == camera
    configure = Mock(wraps=session.observations.configure_camera)
    monkeypatch.setattr(session.observations, "configure_camera", configure)
    session.start_devices()
    assert configure.call_count == int(camera)
    assert session.sensors.start_camera.call_count == int(camera)
    assert session.sensors.start.call_count == int("point_cloud" in fields)
    state = SimpleNamespace(arm=np.zeros(1, ARM_STATE_DTYPE), hand=np.zeros(1, HAND_STATE_DTYPE))
    session.robot.read_state.return_value = state
    session.robot.hand_config = session.runtime.hand
    channels = session.sensors.channels
    if "rgb" in fields:
        channels.camera_ring.write(timestamp_ns=1, rgb=3)
    if "point_cloud" in fields:
        channels.pointcloud_ring.write(timestamp_ns=1, source_camera_sequence=1, point_cloud=4, valid=True)
    builder = session.observations
    row = read_observation(channels, session.robot, needs=builder.needs)
    built = builder.build([builder.project(row)] * 2)
    assert set(built) == set(fields)
    assert built["joint_state"].shape == (2, 19)
    if "rgb" in fields:
        np.testing.assert_array_equal(built["rgb"], 3)
    if "point_cloud" in fields:
        np.testing.assert_array_equal(built["point_cloud"], 4)


def test_pointcloud_worker_reports_each_processed_frame(monkeypatch):
    config = PointCloudConfig(num_points=4)
    channels = SensorChannels(mp.get_context(), camera=CameraConfig(width=4, height=4),
                              pointcloud_num_points=4, include_derived_rgb=True)
    runtime = RealConfig()
    robot = Mock(hand_config=runtime.hand)
    robot.read_state.return_value = SimpleNamespace(arm=None, hand=None)
    needs = ObservationNeeds(point_cloud=True, camera_fields=("rgb",))

    def sample(payload=True):
        return read_observation(channels, robot, needs=needs, include_visual_payloads=payload)

    assert check_observation(sample(), runtime, needs) == ["pointcloud_unavailable"]
    processor = Mock()
    full = np.ones((4, 6), np.float32)
    processor.process.side_effect = [full[:0], full, full[:0], full * 2]
    monkeypatch.setattr("dexmani_real.perception.worker.PointCloudProcessor", Mock(return_value=processor))
    ring = channels.pointcloud_ring
    write = ring.write

    def publish(**fields):
        previous = ring.read()
        seq = write(**fields)
        valid = seq in (2, 4)
        raw, _ = ring.read()
        assert raw["source_camera_sequence"] == seq
        assert raw["timestamp_ns"] == seq * 10
        assert bool(raw["valid"]) == valid
        if not valid:
            assert np.isnan(raw["point_cloud"]).all()
        cloud_only = read_observation(channels, robot, needs=ObservationNeeds(point_cloud=True))
        assert cloud_only.camera == {"timestamp_ns": seq * 10, "ring_sequence": seq}
        if seq == 1:
            SensorWorkers().start(Mock(exitcode=None), may_start=lambda: True, ring=ring, timeout_s=1)
        for payload in (True, False):
            row = sample(payload)
            assert row.pointcloud_valid is valid
            assert row.camera["timestamp_ns"] == seq * 10
            assert row.camera["ring_sequence"] == seq
            if payload:
                np.testing.assert_array_equal(row.camera["rgb"], seq)
            else:
                assert "rgb" not in row.camera
            if valid and payload:
                np.testing.assert_array_equal(row.point_cloud, full * (seq // 2))
            else:
                assert row.point_cloud is None
            issues = check_observation(row, runtime, needs, now_ns=seq * 10 + 1)
            assert issues == ([] if valid else ["pointcloud_invalid"])
            if valid:
                assert check_observation(row, runtime, needs, now_ns=10**12) == ["pointcloud_stale"]
            else:
                roll = Mock(runtime=runtime)
                roll.observations.needs = needs
                assert not Rollout.update_history(roll, row)
                roll.observations.project.assert_not_called()
        if seq == 3:
            # SharedRing may return its previous snapshot after a copy race.
            with monkeypatch.context() as race:
                race.setattr(ring, "read", Mock(return_value=previous))
                assert check_observation(sample(), runtime, needs) == ["pointcloud_unavailable"]
        if seq == 4:
            channels.is_running.value = False
        else:
            channels.camera_ring.write(timestamp_ns=(seq + 1) * 10, rgb=seq + 1, depth=seq + 1)
        return seq

    monkeypatch.setattr(ring, "write", publish)
    channels.camera_ring.write(timestamp_ns=10, rgb=1, depth=1)
    run_pointcloud_worker(channels, config, camera_snapshot(), None)
    assert processor.process.call_count == 4
