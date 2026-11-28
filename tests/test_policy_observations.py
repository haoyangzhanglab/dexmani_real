"""同一 RGB-D／关节快照的离线和在线策略输入必须一致。"""

from types import SimpleNamespace

import numpy as np
import pytest

from dexmani_real.config.perception import PointCloudConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.data.export import (
    FIELD_INPUTS,
    ExportConfig,
    canonical_array_specs,
    export_camera,
    iter_canonical_blocks,
)
from dexmani_real.data.raw import camera_metadata
from dexmani_real.deployment.observation import ObservationBuilder
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.geometry.kinematics import ArmFK, HandFK
from dexmani_real.perception.hand_cloud import HandPointCloud
from dexmani_real.perception.pointcloud import PointCloudProcessor


@pytest.mark.parametrize('fields', [
    ('rgb',),
    ('point_cloud',),
    ('joint_state',),
    ('eef_pose',),
    ('fingertip_xyz',),
    ('hand_pointcloud',),
    ('object_pointcloud',),
    ('finger_tactile_force',),
    ('taxel_tactile_force',),
    ('camera_intrinsic',),
    ('camera_extrinsic',),
    ('rgb', 'joint_state'),
    ('point_cloud', 'joint_state'),
    ('point_cloud', 'rgb', 'camera_intrinsic', 'camera_extrinsic', 'joint_state',
     'eef_pose', 'fingertip_xyz', 'finger_tactile_force'),
    ('hand_pointcloud', 'object_pointcloud', 'joint_state'),
    ('hand_pointcloud', 'fingertip_xyz', 'eef_pose', 'finger_tactile_force', 'taxel_tactile_force'),
])
def test_export_matches_live_observations(fields):
    rng = np.random.default_rng(12)
    frame_count = 3
    rgb = rng.integers(0, 256, (frame_count, 24, 32, 3), dtype=np.uint8)
    values = {
        'depth': np.full((frame_count, 24, 32), 1000, np.uint16),
        'arm_qpos': rng.uniform(-.1, .1, (frame_count, 7)),
        'hand_qpos': rng.uniform(0, .1, (frame_count, 12)),
        'hand_contact': rng.random((frame_count, 5, 3), dtype=np.float32),
        'hand_tactile_force': rng.random((frame_count, 5, 120, 3), dtype=np.float32),
        'object_pointcloud': rng.random((frame_count, 1024, 3), dtype=np.float32),
    }
    snapshot = CameraSnapshot(
        None, CameraIntrinsics(32, 24, 200., 200., 15.5, 11.5,
                               'brown_conrady', (.1, -.01, .001, 0., 0.)),
        .001, np.eye(4),
    )

    class Reader:
        num_frames = frame_count
        meta = camera_metadata(snapshot)

        def read_camera(self, **kwargs):
            return snapshot

        def iter_rgb_frames(self):
            return iter(rgb)

        def __getitem__(self, name):
            # 非 HOI 路径不能访问物体标注。
            assert name != 'object_pointcloud' or name in fields
            return values[name]

    runtime = RealConfig(pointcloud=PointCloudConfig(
        num_points=64, remove_table=False, workspace=(-2., -2., -2., 2., 2., 2.),
    ))
    reader = Reader()
    processing = ExportConfig(pointcloud=runtime.pointcloud)
    camera = export_camera(reader, fields)
    hand_fk = HandFK() if {'hand_pointcloud', 'fingertip_xyz'}.intersection(fields) else None
    hand_cloud = HandPointCloud(hand_fk, 1024) if 'hand_pointcloud' in fields else None
    specs = canonical_array_specs(fields, processing, camera)
    blocks = list(iter_canonical_blocks(
        reader, processing, specs=specs,
        inputs={name for field in fields for name in FIELD_INPUTS[field]},
        arm_fk=ArmFK() if hand_fk is not None or 'eef_pose' in fields else None,
        hand_fk=hand_fk, hand_cloud=hand_cloud, camera=camera, action_targets=None,
    ))
    offline = {key: np.concatenate([block[key] for block in blocks]) for key in fields}
    builder = ObservationBuilder(SimpleNamespace(observation_fields=fields), runtime)
    builder.configure_camera(snapshot)
    assert builder.needs.hoi == ('object_pointcloud' in fields)
    assert builder.needs.point_cloud == ('point_cloud' in fields)
    assert builder.needs.required_tactile == tuple(channel for name, channel in (
        ('finger_tactile_force', 'aggregate'), ('taxel_tactile_force', 'dense'),
    ) if name in fields)
    processor = PointCloudProcessor(
        depth_scale_m=snapshot.depth_scale_m, intrinsics=snapshot.color,
        T_xarm_base_from_color=snapshot.T_xarm_base_from_color,
        table_plane_abcd=None, config=runtime.pointcloud,
    ) if 'point_cloud' in fields else None
    needs_hand = bool({'joint_state', 'fingertip_xyz', 'hand_pointcloud',
                       'finger_tactile_force', 'taxel_tactile_force'}.intersection(fields))
    needs_arm = bool({'joint_state', 'eef_pose', 'fingertip_xyz', 'hand_pointcloud'}.intersection(fields))
    rows = []
    for i in range(frame_count):
        row = SimpleNamespace(
            arm={'qpos': values['arm_qpos'][i:i+1]} if needs_arm else None,
            hand={'qpos': values['hand_qpos'][i:i+1],
                  'tactile_aggregate': values['hand_contact'][i:i+1],
                  'tactile_dense': values['hand_tactile_force'][i:i+1]} if needs_hand else None,
            camera={'ring_sequence': i+1, 'rgb': rgb[i]} if 'rgb' in fields else None,
            point_cloud=processor.process(values['depth'][i], rgb[i]) if processor else None,
            hoi={'object_pointcloud': values['object_pointcloud'][i]} if builder.needs.hoi else None,
        )
        rows.append(builder.project(row))
    online = builder.build(rows)
    assert online.keys() == offline.keys()
    for key in fields:
        assert online[key].dtype == offline[key].dtype
        assert online[key].shape == (frame_count, *specs[key][0])
        np.testing.assert_array_equal(online[key], offline[key], err_msg=key)


def test_delayed_read_preserves_source_times_in_observation_and_raw(monkeypatch):
    import multiprocessing as mp
    import time

    from dexmani_real.config.sensor import CameraConfig
    from dexmani_real.data.raw import TIMING_ROW_DTYPE, encode_timing_row
    from dexmani_real.ipc.sensors import SensorChannels
    from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
    from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
    from dexmani_real.runtime.observation import (
        RAW_RECORDING_NEEDS,
        check_device_feedback,
        check_observation,
        read_observation,
    )

    runtime = RealConfig()
    arm = np.zeros(1, ARM_STATE_DTYPE)
    hand = np.zeros(1, HAND_STATE_DTYPE)
    start = 1_000_000_000
    arm["timestamp_ns"] = start + 10
    hand["timestamp_ns"] = start + 20
    for channel in ("aggregate", "dense"):
        hand[f"tactile_{channel}_timestamp_ns"] = np.arange(5) + start
    robot = SimpleNamespace(hand_config=runtime.hand, read_state=lambda: SimpleNamespace(arm=arm, hand=hand))
    channels = SensorChannels(mp.get_context("spawn"), camera=CameraConfig(height=16, width=16))
    channels.camera_ring.write(timestamp_ns=start + 30, rgb=np.zeros((16, 16, 3), np.uint8),
                               depth=np.zeros((16, 16), np.uint16))
    now = start + 100
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    row = read_observation(channels, robot, needs=RAW_RECORDING_NEEDS)
    timing = np.array(encode_timing_row(row), dtype=TIMING_ROW_DTYPE)
    assert timing["control_ns"] == timing["observation_ns"] == now
    assert timing["arm_ns"] == start + 10 and timing["hand_ns"] == start + 20
    assert timing["camera_ns"] == start + 30
    assert timing["tactile_aggregate_ns"] == timing["tactile_dense_ns"] == start
    assert not check_device_feedback(row, runtime)
    assert not check_observation(row, runtime, RAW_RECORDING_NEEDS)

    now += 10_000_000_000
    delayed = read_observation(channels, robot, needs=RAW_RECORDING_NEEDS)
    assert delayed.observation_timestamp_ns == now
    assert delayed.camera["timestamp_ns"] == start + 30
    assert int(delayed.arm["timestamp_ns"][0]) == start + 10
    assert int(delayed.hand["timestamp_ns"][0]) == start + 20
    assert set(check_device_feedback(delayed, runtime)) == {"arm_feedback_stale", "hand_timestamp_ns_unavailable_or_stale"}
    assert check_observation(delayed, runtime, RAW_RECORDING_NEEDS) == ["camera_source_stale"]


def test_hoi_reader_rejects_previous_episode_and_stale_publication(monkeypatch):
    import multiprocessing as mp

    import dexmani_real.runtime.observation as module
    from dexmani_real.config.perception import HOI_NUM_POINTS
    from dexmani_real.ipc.sensors import SensorChannels

    command = {"episode_id": 2, "after_ns": 1_000_000_000, "after_sequence": 10}
    data = {"episode_id": 1, "timestamp_ns": 1_100_000_000,
            "source_camera_sequence": 11, "object_pointcloud": np.ones((HOI_NUM_POINTS, 3))}
    channels = SensorChannels(mp.get_context("spawn"), hoi=True)
    channels.hoi_request.write(**command)
    channels.hoi_ring.write(**data)
    runtime = SimpleNamespace(execution=SimpleNamespace(hoi_max_age_s=.25))
    monkeypatch.setattr(module.time, "monotonic_ns", lambda: 1_400_000_000)
    assert module.check_hoi_status(channels, runtime) == ["hoi_unavailable"]
    data["episode_id"] = 2
    channels.hoi_ring.write(**data)
    assert module.check_hoi_status(channels, runtime) == ["hoi_stale"]
    data["timestamp_ns"] = 1_300_000_000
    channels.hoi_ring.write(**data)
    assert module.check_hoi_status(channels, runtime) == []
    data["source_camera_sequence"] = command["after_sequence"]
    channels.hoi_ring.write(**data)
    assert module.check_hoi_status(channels, runtime) == ["hoi_unavailable"]
    data["source_camera_sequence"] += 1
    data["timestamp_ns"] = command["after_ns"]
    channels.hoi_ring.write(**data)
    assert module.check_hoi_status(channels, runtime) == ["hoi_unavailable"]
