import json
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
import zarr

from dexmani_real.configs.perception import HOI_NUM_POINTS, PointCloudConfig
from dexmani_real.configs.real import RealConfig
from dexmani_real.dataprocess import conversion
from dexmani_real.dataprocess.annotation import annotate_episode
from dexmani_real.dataprocess.export_zarr import export_zarr
from dexmani_real.deploy import inputs, model_interface
from dexmani_real.deploy.inputs import PolicyInputs
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot, DepthCalibration
from dexmani_real.perception.alignment import Aligned, Unavailable
from dexmani_real.perception.features import RobotFeatures
from dexmani_real.perception.policy_layout import check_processing
from dexmani_real.runtime import observation
from dexmani_real.storage import schema
from dexmani_real.storage.hdf5_reader import RawReader
from dexmani_real.storage.hdf5_writer import RawWriter
from dexmani_real.storage.hoi_annotations import load_hoi, write_hoi


@pytest.mark.parametrize(
    "fields,record,stream,depth,extrinsics",
    [
        (("camera_intrinsic",), False, False, False, False),
        (("camera_extrinsic",), False, False, False, True),
        (("joint_state",), True, True, True, False),
        (("rgb",), False, True, False, False),
        (("point_cloud",), False, True, True, True),
        (("object_pointcloud",), False, True, True, True),
    ],
)
def test_camera_requirements(fields, record, stream, depth, extrinsics):
    inputs = PolicyInputs(SimpleNamespace(observation_fields=fields), RealConfig(), record_rgbd=record)
    assert inputs.camera_config is not None
    assert (inputs.stream_camera, inputs.depth_enabled, inputs.needs_extrinsics) == (stream, depth, extrinsics)
    assert ("camera" in inputs.features.streams) == (stream and not record)


def test_policy_processing_checks_selected_fields_and_alignment():
    runtime = RealConfig()
    features = RobotFeatures(("joint_state", "finger_tactile_force"), runtime.hand_num_points)
    training = features.processing_metadata(runtime, None)
    info = Mock(observation_fields=tuple(features.fields), data_processing=training)
    actual = features.processing_metadata(runtime, None)
    actual["finger_tactile_force"]["calibrated"] = True
    actual["extra"] = {}
    check_processing(info, actual)
    actual["joint_state"]["alignment"]["arm_hz"] += 1
    with pytest.raises(ValueError, match="joint_state.*alignment"):
        check_processing(info, actual)
    for invalid in ({}, {"joint_state": None}):
        with pytest.raises(ValueError, match="joint_state"):
            check_processing(info, invalid)


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("joint_state", "unknown"),
        ("joint_state", {"reference": "unknown"}),
        ("joint_state", {"joints": []}),
        ("joint_state", {"arm_hz": 0}),
        ("finger_tactile_force", {"tactile": []}),
        ("rgb", {"camera_clock": "depth_timestamp_ns"}),
        ("rgb", {"image": None}),
    ],
)
def test_matching_invalid_alignment_is_rejected(field, invalid):
    fields = ("joint_state", "rgb", "finger_tactile_force")
    metadata = RobotFeatures(fields, 0).processing_metadata(RealConfig(), None, rgb_shape=(16, 16))
    info = Mock(observation_fields=(field,), data_processing=metadata)
    # 允许训练集有额外字段。所用字段的对齐定义即便两边相同也必须有效。
    check_processing(info, metadata)
    alignment = metadata[field]["alignment"]
    metadata[field]["alignment"] = alignment | invalid if isinstance(invalid, dict) else invalid
    with pytest.raises(ValueError, match=f"{field}.*alignment"):
        check_processing(info, metadata)


def test_fk_alignment_accepts_extra_sources_but_requires_its_own():
    runtime = RealConfig()
    arm = RobotFeatures(("eef_pose",), 0).processing_metadata(runtime, None)
    both = RobotFeatures(("eef_pose", "fingertip_xyz"), 0).processing_metadata(runtime, None)
    assert arm["eef_pose"]["alignment"]["joints"] == ["arm_qpos"]
    assert both["eef_pose"]["alignment"]["joints"] == ["arm_qpos", "hand_qpos"]
    check_processing(Mock(observation_fields=("eef_pose",), data_processing=both), both)
    both["fingertip_xyz"]["alignment"] = arm["eef_pose"]["alignment"]
    with pytest.raises(ValueError, match="fingertip_xyz.*alignment"):
        check_processing(Mock(observation_fields=("fingertip_xyz",), data_processing=both), both)


def test_alignment_expiry_uses_original_source_deadline(monkeypatch):
    now = 199
    monkeypatch.setattr(observation, "time", SimpleNamespace(monotonic_ns=lambda: now))
    aligned = Aligned({}, 120, 100, 7, 200, "camera_source_stale")
    row = observation.Observation(np.empty(0), None, 125, aligned=aligned)
    assert row.alignment_issue() is None
    now = 200
    assert row.alignment_issue() == "camera_source_stale"
    interrupted = observation.Observation(np.empty(0), None, 125, aligned=aligned, missing="scene_interrupted")
    assert interrupted.alignment_issue() == "scene_interrupted"


@pytest.mark.parametrize("stop,reason", [(True, "scene_interrupted"), (False, "scene_timeout")])
def test_scene_completion_must_survive_final_service(monkeypatch, stop, reason):
    now = 100
    clock = SimpleNamespace(monotonic_ns=lambda: now)
    monkeypatch.setattr(inputs, "time", clock)
    monkeypatch.setattr(model_interface, "time", clock)
    live = PolicyInputs(SimpleNamespace(observation_fields=("point_cloud",)), RealConfig())
    reads = []

    def submit(process, frame):
        reads.append(frame)
        done: Future[int] = Future()
        done.set_result(len(reads))
        return done

    def service():
        nonlocal now
        now = 200
        return not stop

    camera = SimpleNamespace(read_sequence=lambda seq, fields: seq)
    monkeypatch.setattr(live, "scene_worker", SimpleNamespace(submit=submit))
    with pytest.raises(Unavailable, match=reason):
        live._scene(camera, (0, 7), 200, service)
    # 被取消或超时的结果不能留在缓存。后续合格结果可复用到断段为止。
    assert live._scene(camera, (0, 7), 300, None) == 2
    assert live._scene(camera, (0, 7), 300, None) == 2
    assert live._scene(camera, (1, 7), 300, None) == 3
    assert reads == [7, 7, 7]


def write_camera_episode(path):
    path.mkdir()
    k = CameraIntrinsics(16, 16, 20, 20, 8, 8, "distortion.none", (0,) * 5)
    camera = CameraSnapshot("test", k, DepthCalibration(k, 0.001, np.eye(4)), None)
    names = (
        "sequence",
        "timestamp_ns",
        "available_ns",
        "color_frame_number",
        "depth_frame_number",
        "rgb_timestamp_ns",
        "depth_timestamp_ns",
    )
    frames = np.zeros(3, [(key, "i8") for key in names] + [("rgb", "u1", (16, 16, 3)), ("depth", "u2", (16, 16))])
    frames["sequence"] = [21, 22, 23]
    frames["color_frame_number"] = [10, 10, 11]
    frames["depth_frame_number"] = [31, 32, 33]
    frames["rgb_timestamp_ns"] = [10_000_000, 10_000_000, 70_000_000]
    frames["depth_timestamp_ns"] = [9_000_000, 40_000_000, 69_000_000]
    frames["timestamp_ns"] = np.minimum(frames["rgb_timestamp_ns"], frames["depth_timestamp_ns"])
    frames["available_ns"] = [11_000_000, 41_000_000, 71_000_000]
    frames["rgb"] = np.array([10, 10, 20])[:, None, None, None]
    frames["depth"] = np.array([500, 550, 600])[:, None, None]
    ticks = np.zeros(4, schema.TICK_DTYPE)
    ticks["camera_sequence"] = [21, 22, 22, 23]
    ticks["control_ns"] = ticks["cutoff_ns"] = [15_000_000, 45_000_000, 65_000_000, 75_000_000]
    writer = RawWriter(control_hz=16)
    try:
        metadata = {
            **schema.camera_metadata(camera),
            "episode_id": path.name,
            "task_label": "demo",
            "collection_source": "teleop",
            "effective_parameters": '{"camera_config":{"fps":30}}',
            "hand_enabled": False,
        }
        writer.open(path, metadata, {"camera": frames})
        writer.append("camera", frames)
        writer.finish("operator", ticks, [], {}, [])
    finally:
        writer.close()
    summary = {"episode_id": path.name, "termination_reason": "operator", "error_stages": [], "submission_failures": []}
    (path / "episode.json").write_text(json.dumps(summary), encoding="utf-8")
    return path, camera, frames


@pytest.fixture
def camera_episode(tmp_path):
    return write_camera_episode(tmp_path / "episode_1")


@pytest.mark.parametrize("key", ["streams/depth", "streams/camera", "control/commands", "camera_config"])
def test_malformed_raw_rejects_only_its_episode(camera_episode, key):
    path, _, _ = camera_episode
    root = path.parent
    bad, _, _ = write_camera_episode(root / "episode_0")
    with h5py.File(bad / "data.h5", "r+") as raw:
        if key == "camera_config":
            raw["meta"].attrs["effective_parameters"] = "{}"
        else:
            del raw[key]
            raw.create_group(key)

    fields = ("rgb", "depth")
    report = export_zarr(root, root / "out", RealConfig(), fields=fields)
    assert [item["episode"] for item in report["rejected_episodes"]] == [bad.name]
    assert list(report["source_metadata"]) == [path.name]
    data = zarr.open_group(report["path"], mode="r")["data"]
    assert data["depth"].shape == (4, 16, 16)
    np.testing.assert_array_equal(data["depth"][:, 8, 8], [500, 550, 550, 600])
    np.testing.assert_array_equal(data["rgb"][:, 8, 8, 0], [10, 10, 10, 20])
    with pytest.raises(schema.RawDataError, match="required Raw episode_0"):
        export_zarr(root, root / "required", RealConfig(), fields=fields, include=[bad.name])
    assert not (root / "required").exists()


def test_native_rgbd_and_repeated_sources(camera_episode, monkeypatch):
    path, camera, frames = camera_episode
    with RawReader(path) as reader:
        rows = list(reader.iter_camera_frames(needed=[False, True, True]))
        assert rows[0] is None and rows[1]["timestamp_ns"] == 10_000_000
        assert rows[1]["sequence_id"] == 22
        np.testing.assert_array_equal(rows[1]["rgb"], frames["rgb"][0])
        np.testing.assert_array_equal(rows[1]["depth"], frames["depth"][1])
        # 修补帧之后仍可能回到更早的直接观测，且两者可能跨批。
        monkeypatch.setattr(conversion, "MAX_BATCH_FRAMES", 2)
        for fields in [("rgb", "depth"), ("depth",)]:
            if fields == ("depth",):
                monkeypatch.setattr(reader, "iter_camera_frames", lambda **kw: pytest.fail("unexpected RGB decode"))
            reasons = np.array(["", "", "", "outside_prefix"], dtype="U48")
            aligned = conversion.AlignedRows(camera, {}, np.array([0, 1, 0, 2]), np.arange(3), reasons)
            batches = conversion.feature_batches(reader, aligned, RobotFeatures(fields, 0), None, None, hoi=None)
            accepted = [(i, block["depth"][j, 8, 8]) for indices, block in batches for j, i in enumerate(indices)]
            assert accepted == [(0, 500), (1, 550), (2, 500)]


def test_empty_cloud_splits_segments_at_every_reference(camera_episode, monkeypatch):
    path, _, _ = camera_episode
    with h5py.File(path / "data.h5", "r+") as raw:
        # 邻近深度像素相隔约 5 mm。中间帧没有有效深度，两个控制拍跨批引用它。
        for stream in ("color", "depth"):
            raw["meta"].attrs[f"camera_{stream}_intrinsics"] = [100, 0, 8, 0, 100, 8, 0, 0, 1]
        raw["meta"].attrs["camera_T_xarm_base_from_color"] = np.eye(4).ravel()
        raw["streams/depth"][1] = 0
    monkeypatch.setattr(conversion, "MAX_BATCH_FRAMES", 2)
    config = PointCloudConfig(num_points=8, remove_table=False, workspace=(-1, -1, 0, 1, 1, 1))
    runtime = RealConfig(pointcloud=config)
    root = path.parent
    fields = ("point_cloud", "depth")
    report = export_zarr(root, root / "out", runtime, fields=fields)
    assert report["source_metadata"][path.name]["rejections"] == {"pointcloud_invalid": 2}
    store = zarr.open_group(report["path"], mode="r")
    assert store.attrs["source_row_ranges"] == [[0, 1], [3, 4]]
    np.testing.assert_array_equal(store["meta/episode_ends"][:], [1, 2])
    np.testing.assert_array_equal(store["data/depth"][:, 8, 8], [500, 600])
    np.testing.assert_allclose(store["data/point_cloud"][:, 0, 2], [0.5, 0.6])
    with pytest.raises(schema.RawDataError, match="point_cloud unavailable at camera frame 1"):
        export_zarr(root, root / "strict", runtime, fields=fields, include=[path.name], strict_missing=True)
    assert not (root / "strict").exists()


def test_live_cloud_uses_frozen_source_across_gaps(camera_episode, monkeypatch):
    path, _, _ = camera_episode
    clouds = np.zeros(
        2,
        [
            ("sequence", "i8"),
            ("sequence_id", "i8"),
            ("timestamp_ns", "i8"),
            ("available_ns", "i8"),
            ("object_pointcloud", "f4", (HOI_NUM_POINTS, 3)),
        ],
    )
    clouds["sequence"], clouds["sequence_id"] = [90, 91], [21, 23]
    clouds["timestamp_ns"] = [9_000_000, 69_000_000]
    clouds["available_ns"] = [12_000_000, 72_000_000]
    clouds["object_pointcloud"] = np.array([1, 2])[:, None, None]
    with h5py.File(path / "data.h5", "r+") as raw:
        raw.create_dataset("streams/cloud", data=clouds)
        raw["control/ticks"]["cloud_sequence"] = [90, 90, 90, 91]
        raw["control/ticks"]["camera_floor"] = [21, 21, 22, 22]
        meta = raw["meta"].attrs
        meta["camera_T_xarm_base_from_color"] = np.eye(4).ravel()
        settings = {
            "object_names": ["cube"],
            "template_id": "cube",
            "tracking_config": {},
            "hold_max_age_s": 0.1,
            "repair_gaps": False,
        }
        params = json.loads(meta["effective_parameters"])
        params["actual_processing"] = {"object_pointcloud": settings}
        meta["effective_parameters"] = json.dumps(params)

    # 第 2 拍已有更新的深度，但点云仍源自 21。第 3 拍跨段后禁止再引用 21。
    with RawReader(path) as reader:
        anchors, annotations = reader.tracking
        assert annotations is None
        np.testing.assert_array_equal(anchors, [21, 21, 21, 23])
        np.testing.assert_array_equal(reader.latest("cloud", 1)["object_pointcloud"], clouds[0]["object_pointcloud"])
    monkeypatch.setattr(conversion, "MAX_BATCH_FRAMES", 2)
    report = export_zarr(path.parent, path.parent / "out", RealConfig(), fields=("object_pointcloud", "depth"))
    store = zarr.open_group(report["path"], mode="r")
    assert store.attrs["source_row_ranges"] == [[0, 2], [3, 4]]
    assert report["source_metadata"][path.name]["rejections"] == {"hoi_unavailable": 1}
    np.testing.assert_array_equal(store["data/depth"][:, 8, 8], [500, 500, 600])
    np.testing.assert_array_equal(store["data/object_pointcloud"][:], clouds["object_pointcloud"][[0, 0, 1]])


@pytest.mark.parametrize("fields", [("depth",), ("rgb", "depth")])
def test_truncated_depth_stream_rejected_even_if_last_frame_unused(camera_episode, fields):
    path, _, _ = camera_episode
    with h5py.File(path / "data.h5", "r+") as raw:
        raw["streams/depth"].resize(2, axis=0)
    with RawReader(path) as reader, pytest.raises(schema.RawDataError, match="inconsistent native depth"):
        features = RobotFeatures(fields, 0)
        reasons = np.array(["", "", "", "outside_prefix"], dtype="U48")
        aligned = conversion.read_inputs(reader, features, RealConfig(), reasons, None, strict=False)
        list(conversion.feature_batches(reader, aligned, features, None, None, hoi=None))


def test_repaired_frame_never_becomes_hold_anchor():
    class Tracker:
        def initialize(self, frame, prompts):
            return self.track(frame)

        def track(self, frame):
            return SimpleNamespace(poses={"cube": np.eye(4)} if frame.source_sequence in (51, 54) else {})

        def refine_from_pose(self, name, frame, seed, seed_ns):
            if frame.source_sequence == 52:
                pose = seed.copy()
                pose[0, 3] = 0.01
                return pose, None
            return None

    timing = np.zeros(5, [("timestamp_ns", "u8"), ("sequence", "i8"), ("available_ns", "i8")])
    timing["sequence"] = np.arange(51, 56)
    timing["available_ns"] = timing["timestamp_ns"] = np.arange(1, 6) * 50_000_000
    frames = [SimpleNamespace(source_sequence=i) for i in timing["sequence"]]
    poses, valid, meta = annotate_episode(
        frames, Tracker(), ["cube"], timing, [0, 4], hoi_max_age_s=0.25, repair_gaps=True
    )
    assert valid[:, 0].tolist() == [True, True, True, True, False]
    assert meta["short_hold"]["held_rows"] == {2: 51}
    assert meta["offline_backtrack"] == {"cube": [52]}
    np.testing.assert_allclose(poses[:4, 0, 0, 3], [0, 0.01, 0, 0])


def test_hoi_preserves_camera_sequence_and_nanosecond_deadline(camera_episode):
    path, camera, _ = camera_episode
    timing = np.zeros(3, [("timestamp_ns", "u8"), ("sequence", "i8"), ("available_ns", "i8")])
    timing["sequence"] = [51, 52, 53]
    origin = 2**54
    timing["timestamp_ns"] = [origin, origin + 20_000_000, origin + 40_000_000]
    timing["available_ns"] = [origin + 1, origin + 49_999_999, origin + 50_000_000]
    tracker = SimpleNamespace(
        initialize=lambda frame, prompts: SimpleNamespace(poses={"cube": np.eye(4)}),
        track=lambda frame: SimpleNamespace(poses={}),
    )
    starts = np.array([0])
    poses, valid, config = annotate_episode(
        range(3), tracker, ["cube"], timing, starts, hoi_max_age_s=0.05, repair_gaps=False
    )
    assert valid[:, 0].tolist() == [True, True, False]
    template = {
        "object_names": np.array(["cube"]),
        "points_local": np.ones((HOI_NUM_POINTS, 3), np.float32),
        "offsets": np.array([0, HOI_NUM_POINTS]),
    }
    output = path / "hoi.h5"
    write_hoi(
        output,
        template,
        poses,
        camera,
        timing=timing,
        segment_starts=starts,
        tracking_config=config,
        object_valid=valid,
    )
    with h5py.File(output) as data:
        assert data["camera_timing"].dtype == np.dtype([("camera_ns", "i8"), ("camera_sequence", "i8")])
        np.testing.assert_array_equal(data["camera_timing"]["camera_ns"], timing["timestamp_ns"])
        np.testing.assert_array_equal(data["observation_ns"][:], timing["available_ns"])
    assert load_hoi(output, timing, starts, camera).source_rows.tolist() == [0, 0, 2]
    timing["available_ns"][1] += 1
    with pytest.raises(schema.RawDataError, match="observation_ns differs"):
        load_hoi(output, timing, starts, camera)
