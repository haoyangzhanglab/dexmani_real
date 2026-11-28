import sys
from types import SimpleNamespace

import numpy as np


def stub_backend(monkeypatch, tracker=None):
    def from_camera(camera, data, *, source_sequence):
        return SimpleNamespace(**data, source_sequence=source_sequence)

    monkeypatch.setitem(sys.modules, "cordvip_geometry", SimpleNamespace(
        SceneTracker=lambda *args, **kwargs: tracker,
        RGBDFrame=SimpleNamespace(from_camera=from_camera),
    ))


def test_gap_repair_respects_source_freshness_and_segment_boundaries(monkeypatch):
    from dexmani_real.perception import annotation

    rgb = np.zeros((8, 8, 3), np.uint8)
    reader = SimpleNamespace(iter_rgb_frames=lambda: iter([rgb + i for i in range(3)]))
    stub_backend(monkeypatch)
    def refine(name, frame, seed, stamp):
        assert frame.source_sequence == 2 and frame.timestamp_ns == 1_050_000_000
        assert np.all(frame.rgb == 1) and np.all(frame.depth == 2)
        return seed.copy(), {"mask_source": 0}

    tracker = SimpleNamespace(refine_from_pose=refine)
    timing = np.array(
        [(1, 1_000_000_000), (2, 1_050_000_000), (3, 1_100_000_000)],
        dtype=[("camera_sequence", "i8"), ("camera_ns", "i8")],
    )
    for starts, fresh, repaired in (
        ([0], [True, True, True], True),
        ([0, 2], [True, True, True], False),
        ([0], [True, False, True], False),
    ):
        poses = np.tile(np.eye(4), (3, 1, 1, 1))
        valid = np.array([[True], [False], [True]])
        quality = [({},), ({},), ({},)]
        result = annotation.repair_short_gaps(
            reader, tracker, ["object"], poses, timing, quality, valid, np.array(fresh),
            camera=None, depth=np.arange(1, 4)[:, None, None], segment_starts=np.array(starts),
        )
        assert bool(valid[1, 0]) == repaired
        assert result == ({"object": [2]} if repaired else {})


def test_hoi_inflight_publication_after_episode_change_and_stop(monkeypatch):
    import multiprocessing as mp

    import dexmani_real.perception.hoi_worker as module
    from dexmani_real.config.perception import HOI_NUM_POINTS
    from dexmani_real.config.sensor import CameraConfig
    from dexmani_real.deployment.rollout import Rollout
    from dexmani_real.ipc.sensors import SensorChannels
    from dexmani_real.runtime.observation import check_hoi_status

    channels = SensorChannels(
        mp.get_context("spawn"), camera=CameraConfig(width=16, height=16), hoi=True, include_derived_rgb=True,
    )
    rollout = Rollout.__new__(Rollout)
    rollout.sensors = SimpleNamespace(channels=channels)
    runtime = SimpleNamespace(execution=SimpleNamespace(hoi_max_age_s=.25))
    now = [1_000_000_000]
    monkeypatch.setattr(module.time, "monotonic_ns", lambda: now[0])
    monkeypatch.setattr(module.signal, "signal", lambda *args: None)
    camera = SimpleNamespace(
        color=SimpleNamespace(matrix=lambda: np.eye(3), distortion_model="none",
                              distortion_coeffs=(0.,) * 5),
        depth_scale_m=.001, T_xarm_base_from_color=np.eye(4),
    )
    template = {"object_names": ["cup"], "offsets": [0, HOI_NUM_POINTS],
                "points_local": np.ones((HOI_NUM_POINTS, 3), dtype=np.float32)}

    def publish_camera(index):
        channels.camera_ring.write(
            timestamp_ns=1_000_000_000 + index * 100_000_000,
            rgb=np.full((16, 16, 3), index, np.uint8), depth=np.ones((16, 16), np.uint16),
        )

    tracked = []

    def track(frame, *, initialize):
        now[0] = int(frame.timestamp_ns)
        tracked.append((frame.source_sequence, initialize))
        if frame.source_sequence == 1:
            rollout._request_hoi(2)
        if frame.source_sequence == 4:
            last, _ = channels.hoi_ring.read()
            assert last["source_camera_sequence"] == 2 and last["timestamp_ns"] == 1_200_000_000
            np.testing.assert_array_equal(last["rgb"], np.full((16, 16, 3), 2))
            np.testing.assert_array_equal(last["object_pointcloud"], template["points_local"])
        if frame.source_sequence < 4:
            publish_camera(frame.source_sequence + 1)
        else:
            rollout._request_hoi(0)
            channels.is_running.value = False
        return SimpleNamespace(poses={} if frame.source_sequence == 3 else {"cup": np.eye(4)},
                               quality={"cup": {}}, failures={})

    stub_backend(monkeypatch, SimpleNamespace(initialize=lambda frame, prompts: track(frame, initialize=True),
                                              track=lambda frame: track(frame, initialize=False)))
    statuses = []
    write = channels.hoi_ring.write

    def publish(**data):
        write(**data)
        statuses.append((int(data["episode_id"]), check_hoi_status(channels, runtime)))

    monkeypatch.setattr(channels.hoi_ring, "write", publish)
    rollout._request_hoi(1)
    publish_camera(1)
    module.run_hoi_worker(channels, camera, template, {}, {}, object())
    assert tracked == [(1, True), (2, True), (3, False), (4, False)]
    assert statuses == [(1, ["hoi_unavailable"]), (2, []), (2, ["hoi_unavailable"])]


def test_hold_uses_original_stamp_and_resets_at_duplicate_segment_start():
    from dexmani_real.perception.annotation import hold_recent_scene

    sequences = [1, 2, 2, 3, 3, 4]
    stamps = [100, 108, 108, 120, 120, 125]
    now = [100, 109, 110, 120, 121, 125]
    timing = np.rec.fromarrays([sequences, stamps, now], names="camera_sequence,camera_ns,observation_ns")
    poses = np.tile(np.eye(4), (6, 1, 1, 1))
    valid = np.array([[True], [False], [False], [True], [True], [False]])
    observed = valid.all(axis=1)
    held = hold_recent_scene([0, 4], poses, timing, [({},)] * 6, valid, observed, np.ones(6, bool), 1e-8)
    assert held == {1: 1}
    assert valid[:, 0].tolist() == [True, True, False, True, True, False]


def test_template_order_and_batched_transforms(tmp_path):
    import json
    import os

    from dexmani_real.perception.hoi import load_hoi_task, transform_task_points

    (tmp_path / "task.json").write_text(json.dumps({"objects": [{"name": "a"}, {"name": "b"}]}))
    for name in ("a", "b"):
        mesh = tmp_path / name / "mesh"
        mesh.mkdir(parents=True)
        source = mesh / "mesh_m.obj"
        source.touch()
        tracking = mesh / "mesh_tracking.obj"
        tracking.touch()
        os.utime(tracking, ns=(source.stat().st_mtime_ns,) * 2)
    (tmp_path / "hoi").mkdir()
    points = np.arange(3072, dtype="f4").reshape(1024, 3) / 1024
    np.savez(tmp_path / "hoi/template.npz", object_names=["b", "a"], offsets=[0, 800, 1024], points_local=points)
    template, meshes, prompts = load_hoi_task(tmp_path)
    assert list(meshes) == list(prompts) == ["b", "a"]
    base = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, 0, 3] = 4
    expected = points @ base[:3, :3].T + base[:3, 3]
    expected[800:, 1] += 4
    np.testing.assert_allclose(transform_task_points(template, poses, base), expected)
    np.testing.assert_allclose(transform_task_points(template, poses[None], base), expected[None])


def test_track_episode_reuses_original_camera_sequence(monkeypatch):
    from dexmani_real.perception.annotation import track_episode

    stub_backend(monkeypatch)
    timing = np.rec.fromarrays([[1, 1, 2], [100, 100, 115]], names="camera_sequence,camera_ns")
    rgb = np.zeros((2, 2, 3), np.uint8)
    reader = SimpleNamespace(iter_rgb_frames=lambda: iter([rgb] * 3))
    calls = []

    def result(frame, *, initialize):
        calls.append((initialize, frame.source_sequence, frame.timestamp_ns))
        return SimpleNamespace(poses={"a": np.eye(4)} if initialize else {},
                               quality={"a": {}}, failures={})

    tracker = SimpleNamespace(initialize=lambda frame, prompts: result(frame, initialize=True),
                              track=lambda frame: result(frame, initialize=False))
    for _ in range(2):
        poses, _, valid = track_episode(reader, tracker, {"object_names": ["a"]}, {"a": "a"},
                                       timing, camera=None, depth=np.ones((3, 2, 2)))
        np.testing.assert_array_equal(poses[0], poses[1])
        assert valid[:, 0].tolist() == [True, True, False]
    assert calls == [(True, 1, 100), (False, 2, 115)] * 2


def _run_failing_tracker(channels, fail_at):
    from dexmani_real.perception.hoi_worker import run_hoi_worker

    class Tracker:
        def __init__(self, *args, **kwargs):
            if fail_at == "startup":
                raise RuntimeError("model load failed")

        def initialize(self, frame, prompts):
            raise RuntimeError("model execution failed")

    sys.modules["cordvip_geometry"] = SimpleNamespace(
        SceneTracker=Tracker, RGBDFrame=SimpleNamespace(from_camera=lambda *args, **kwargs: object()),
    )
    run_hoi_worker(channels, None, {"object_names": ["cup"]}, {}, {}, object())


def test_hoi_worker_fault_exits_and_is_reported():
    import multiprocessing as mp

    import pytest

    from dexmani_real.config.sensor import CameraConfig
    from dexmani_real.ipc.sensors import SensorChannels
    from dexmani_real.robot.commands import RobotError
    from dexmani_real.runtime.lifecycle import SensorWorkers

    ctx = mp.get_context("spawn")
    for fail_at in ("startup", "initialize"):
        channels = SensorChannels(ctx, camera=CameraConfig(width=16, height=16), hoi=True)
        channels.hoi_request.write(episode_id=1, after_ns=0, after_sequence=0)
        channels.camera_ring.write(timestamp_ns=1, rgb=np.zeros((16, 16, 3)), depth=np.ones((16, 16)))
        workers = SensorWorkers(channels)
        child = ctx.Process(name="hoi", target=_run_failing_tracker, args=(channels, fail_at))
        workers.start(child, may_start=lambda: True)
        try:
            child.join(5)
            assert child.exitcode == 1
            assert bool(channels.hoi_ready.value) == (fail_at == "initialize")
            assert channels.hoi_ring.latest_sequence == 0
            with pytest.raises(RobotError, match="sensor worker hoi exited: exitcode=1"):
                workers.check()
        finally:
            if child.is_alive():
                child.terminate()
                child.join(2)
            child.close()


def test_visualizer_uses_observed_source_for_offsets(monkeypatch):
    from unittest.mock import MagicMock, Mock

    from scripts import visualize_episode as viewer

    timing = np.rec.fromarrays(
        [[10, 11, 12, 13], [1000, 2000, 3000, 4000], [1100, 2100, 3100, 4100], [900, 1900, 2900, 3900]],
        names="camera_sequence,camera_ns,arm_ns,hand_ns",
    )
    # 只绘制前三行；第 2 行没有完整点云。
    annotations = MagicMock()
    annotations.attrs = {"tracking_config": '{"short_hold":{"held_rows":{"1":10,"3":10}}}'}
    annotations.__getitem__.return_value = {}
    reader = SimpleNamespace(hoi_file=annotations)
    rr = Mock()
    visualizer = SimpleNamespace(rr=rr, reader=reader, frame_count=3, time_ns=np.arange(3),
                                 camera_model=SimpleNamespace(color=None), T_xarm_base_from_color=None,
                                 hoi_valid=np.array([True, True, False]))
    rr.Scalar.columns.side_effect = lambda scalar: scalar
    monkeypatch.setattr(viewer, "log_camera_geometry", lambda *args: None)
    viewer.EpisodeVisualizer.log_recording_data(visualizer, [], timing[:3])
    logged = {call.args[0]: call.kwargs["columns"] for call in rr.send_columns.call_args_list}
    np.testing.assert_allclose(logged["hoi/arm_source_offset_ms"], np.array([100, 1100, np.nan]) / 1e6)
    np.testing.assert_allclose(logged["hoi/hand_source_offset_ms"], np.array([-100, 900, np.nan]) / 1e6)
