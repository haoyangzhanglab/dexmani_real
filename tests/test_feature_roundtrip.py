"""实际视频、Raw、Canonical 与 CPU 策略入口的对照。"""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import zarr

from dexmani_real.config.perception import PointCloudConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.data.export import FIELD_INPUTS, ExportConfig, export_zarr
from dexmani_real.data.hoi import write_hoi
from dexmani_real.data.raw import (
    CAMERA_TIMING_FIELDS,
    RawReader,
    RawWriter,
    camera_metadata,
)
from dexmani_real.deployment.observation import OBSERVATION_FIELDS, ObservationBuilder
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.geometry.kinematics import ArmFK, HandFK
from dexmani_real.perception.pointcloud import PointCloudProcessor
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.observation import Observation


@pytest.fixture
def recording(tmp_path):
    rng = np.random.default_rng(42)
    base_from_color = np.array(
        [[0, -1, 0, 0.23], [1, 0, 0, -0.1], [0, 0, 1, 0.15], [0, 0, 0, 1.0]]
    )
    color = CameraIntrinsics(
        64, 48, 145.0, 149.0, 30.3, 22.7, "brown_conrady", (1.6, 0.02, 0.015, -0.02, 0)
    )
    camera = CameraSnapshot("test", color, 0.00025, base_from_color)
    config = RealConfig(
        pointcloud=PointCloudConfig(num_points=96, workspace=(-1, -1, 0, 1, 1, 1))
    )
    rows = []
    path = tmp_path / "episode_0"
    path.mkdir()
    writer = RawWriter(path, control_hz=20)
    try:
        writer.open(
            dict(
                camera_metadata(camera),
                collection_source="policy_rollout",
                task_label="synthetic",
            )
        )
        for i in range(5):
            stamp = 1000000000 + 50000000 * i
            arm = np.zeros(1, ARM_STATE_DTYPE)
            hand = np.zeros(1, HAND_STATE_DTYPE)
            arm["qpos"] = rng.uniform(-0.2, 0.2, 7)
            hand["qpos"] = rng.uniform(0.01, 0.1, 12)
            hand["tactile_aggregate"] = rng.random((5, 3))
            hand["tactile_dense"] = rng.random((5, 120, 3))
            for name in (
                "timestamp_ns",
                "tactile_aggregate_timestamp_ns",
                "tactile_dense_timestamp_ns",
            ):
                hand[name] = stamp
            arm["timestamp_ns"] = stamp
            rgb = rng.integers(256, size=(48, 64, 3), dtype=np.uint8)
            depth = (2100 + i + np.indices((48, 64))[1]).astype(np.uint16)
            row = Observation(
                arm=arm,
                hand=hand,
                camera={
                    "rgb": rgb,
                    "depth": depth,
                    "timestamp_ns": stamp,
                    "ring_sequence": i + 1,
                },
                vr=None,
                point_cloud=None,
                observation_timestamp_ns=stamp + 1,
                control_timestamp_ns=stamp,
            )
            rows.append(row)
            command = (
                SimpleNamespace(arm_qpos=np.full(7, 0.41), hand_qpos=np.full(12, 0.31))
                if i == 1
                else None
            )
            writer.append_frame(row, command, segment_start=i == 3)
        writer.finish("operator", xhand_crc_counts={})
    finally:
        writer.close()
    with RawReader(path) as reader:
        timing = reader["timing/rows"].fields(CAMERA_TIMING_FIELDS)[:]
    template = {
        "points_local": rng.random((1024, 3), dtype=np.float32),
        "object_names": ["cup"],
        "offsets": [0, 1024],
    }
    poses = np.tile(np.eye(4), (5, 1, 1, 1))
    poses[:, 0, 0, 3] = np.arange(5) * 0.01
    write_hoi(
        path / "hoi.h5",
        template,
        poses,
        base_from_color,
        camera_timing=timing,
        tracking_config={},
        quality=[[{}] for _ in rows],
        object_valid=np.ones((5, 1), bool),
    )
    return path, rows, config, camera


def test_decoded_features_and_codec_error(recording, tmp_path):
    path, rows, config, camera = recording
    plane = (0.0, 0.0, 1.0, -0.2)
    target = tmp_path / "canonical.zarr"
    processing = ExportConfig(pointcloud=config.pointcloud, table_plane_abcd=plane)
    export_zarr(path, target, processing=processing)
    root = zarr.open_group(str(target), mode="r")
    data = root["data"]
    assert set(data) == set(FIELD_INPUTS)
    np.testing.assert_array_equal(root["meta/episode_ends"][:], [3, 5])
    assert root.attrs["source_row_ranges"] == [[0, 3], [3, 5]]
    assert root.attrs["source_episodes"] == [path.name] * 2
    arm_fk, hand_fk = ArmFK(), HandFK()
    tip_names = ("thumb_rota_tip", "index_rota_tip", "mid_tip", "ring_tip", "pinky_tip")
    tip_ids = [hand_fk.model.getFrameId("right_hand_" + name) for name in tip_names]
    model_fields = OBSERVATION_FIELDS - {"object_pointcloud"}
    scene = ObservationBuilder(
        SimpleNamespace(observation_fields=sorted(model_fields)), config
    )
    hoi = ObservationBuilder(
        SimpleNamespace(observation_fields=("object_pointcloud", "joint_state")), config
    )
    scene.configure_camera(camera)
    hoi.configure_camera(None)
    processor = PointCloudProcessor(
        depth_scale_m=camera.depth_scale_m,
        intrinsics=camera.color,
        T_xarm_base_from_color=camera.T_xarm_base_from_color,
        table_plane_abcd=plane,
        config=config.pointcloud,
    )
    k = camera.color.matrix()
    maps = cv2.initUndistortRectifyMap(
        k, np.array(camera.color.distortion_coeffs), None, k, (64, 48), cv2.CV_32FC1
    )
    scene_history, hoi_history = [], []
    errors = {name: [] for name in ("raw_rgb", "pinhole_rgb", "xyz", "cloud_rgb")}
    with RawReader(path) as reader:
        for i, (row, rgb) in enumerate(
            zip(rows, reader.iter_rgb_frames(), strict=True)
        ):
            depth = reader["depth"][i]
            np.testing.assert_array_equal(depth, row.camera["depth"])
            np.testing.assert_array_equal(
                data["depth"][i], cv2.remap(depth, *maps, cv2.INTER_NEAREST)
            )
            np.testing.assert_array_equal(
                data["rgb"][i], cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
            )
            original = row.camera["rgb"]
            a = row.arm.copy()
            h = row.hand.copy()
            a["qpos"], h["qpos"] = reader["arm_qpos"][i], reader["hand_qpos"][i]
            h["tactile_aggregate"] = reader["hand_contact"][i]
            h["tactile_dense"] = reader["hand_tactile_force"][i]
            cloud = processor.process(depth, rgb)
            # Rotation is about Z. Voxel means must stay within the source depth interval.
            base_z = depth.astype(np.float32) * np.float32(camera.depth_scale_m) + np.float32(.15)
            assert base_z.min() <= cloud[:, 2].min() <= cloud[:, 2].max() <= base_z.max()
            payload = SimpleNamespace(
                arm=a,
                hand=h,
                point_cloud=cloud,
                camera={"rgb": rgb, "ring_sequence": i + 1},
                hoi={"object_pointcloud": reader["object_pointcloud"][i]},
            )
            scene_history.append(scene.project(payload))
            hoi_history.append(hoi.project(payload))
            live_cloud = processor.process(depth, original)
            for name, first, second in (
                ("raw_rgb", original, rgb),
                (
                    "pinhole_rgb",
                    cv2.remap(original, *maps, cv2.INTER_LINEAR),
                    data["rgb"][i],
                ),
                ("xyz", live_cloud[:, :3], cloud[:, :3]),
                ("cloud_rgb", live_cloud[:, 3:], cloud[:, 3:]),
            ):
                errors[name].append(np.abs(first.astype(np.float64) - second))
            q = np.r_[row.arm["qpos"][0], row.hand["qpos"][0]]
            if i in (0, 3):
                held = q
            elif i == 1:
                held = np.r_[np.full(7, 0.41), np.full(12, 0.31)]
            for field, joints in (("eef_pose", q), ("action_ee", held)):
                pose = arm_fk.forward(joints[:7])
                expected = np.r_[pose[:3, 3], pose[:3, 0], pose[:3, 1]]
                if field == "action_ee":
                    expected = np.r_[expected, held[7:]]
                np.testing.assert_array_equal(
                    data[field][i], expected.astype(np.float32)
                )
            tips = (
                arm_fk.forward(q[:7])
                @ arm_fk.eef_from_handbase
                @ hand_fk.forward(q[7:], tip_ids)
            )
            np.testing.assert_array_equal(
                data["fingertip_xyz"][i], tips[:, :3, 3].astype(np.float32)
            )
            np.testing.assert_array_equal(data["joint_state"][i], q.astype(np.float32))
            np.testing.assert_array_equal(data["action"][i], held.astype(np.float32))
            np.testing.assert_array_equal(
                data["finger_tactile_force"][i], row.hand["tactile_aggregate"][0]
            )
            np.testing.assert_array_equal(
                data["taxel_tactile_force"][i], row.hand["tactile_dense"][0]
            )
    arrays = scene.build(scene_history) | hoi.build(hoi_history)
    assert arrays.keys() == OBSERVATION_FIELDS
    for name, value in arrays.items():
        assert value.dtype == data[name].dtype
        np.testing.assert_array_equal(value, data[name][:], err_msg=name)
    np.testing.assert_array_equal(
        arrays["camera_extrinsic"][0],
        np.linalg.inv(camera.T_xarm_base_from_color)[:3].ravel().astype("f4"),
    )
    np.testing.assert_array_equal(arrays["camera_intrinsic"][0], k.ravel().astype("f4"))
    assert np.max(errors["xyz"]) == 0
    for name, differences in errors.items():
        print(f"{name}: MAE={np.mean(differences):.9g} max={np.max(differences):.9g}")


def test_training_and_runtime_consume_same_file_features(recording, tmp_path):
    import torch
    from dexmani_policy.datasets.demonstration import DemonstrationDataset
    from dexmani_policy.deployment import prepare_observations

    path, _, config, _ = recording
    target = tmp_path / "training.zarr"
    export_zarr(
        path,
        target,
        processing=ExportConfig(
            pointcloud=config.pointcloud, table_plane_abcd=(0, 0, 1, 0)
        ),
    )
    data = zarr.open_group(str(target), mode="r")["data"]
    calibrated = ["point_cloud", "rgb", "camera_intrinsic", "camera_extrinsic"]
    for fields, width in (
        (["rgb", "joint_state"], None),
        (["point_cloud", "joint_state"], 6),
        (calibrated, 3),
        (
            calibrated
            + [
                "joint_state",
                "eef_pose",
                "fingertip_xyz",
                "finger_tactile_force",
                "taxel_tactile_force",
            ],
            3,
        ),
        (["hand_pointcloud", "object_pointcloud", "joint_state"], 3),
    ):
        dataset = DemonstrationDataset(
            target, sensor_modalities=fields, horizon=2, obs_horizon=2, pc_dim=width
        )
        train = dataset[0]["obs"]
        history = {name: data[name][:2] for name in fields}
        dims = {
            name: width
            if name in {"point_cloud", "hand_pointcloud", "object_pointcloud"}
            else v.shape[-1]
            for name, v in history.items()
        }
        kwargs = {
            "normalization_dims": dims,
            "n_obs_steps": 2,
            "device": "cpu",
            "rgb_preprocessing": {"resize_hw": None, "center_crop_hw": None},
        }
        assert train.keys() == set(fields)
        torch.testing.assert_close(
            prepare_observations(history, **kwargs),
            {name: tensor.unsqueeze(0) for name, tensor in train.items()},
            rtol=0, atol=0,
        )
        if "rgb" in fields:
            with pytest.raises(ValueError, match="uint8"):
                prepare_observations(
                    dict(history, rgb=history["rgb"].astype("f4")), **kwargs
                )


@pytest.mark.parametrize(
    ("field", "damage", "detail"),
    [
        ("point_cloud", "depth_scale", "depth_scale"),
        ("point_cloud", "camera_T_xarm_base_from_color", "extrinsics"),
        ("point_cloud", "empty", "unavailable at row 1"),
        ("eef_pose", "arm_qpos", "nonfinite values at row 1"),
        ("joint_state", "hand_qpos", "hand_qpos"),
        ("object_pointcloud", "invalid_hoi", "invalid rows"),
        ("object_pointcloud", "missing_offsets", "template/offsets"),
        ("object_pointcloud", "camera_sequence", "camera_timing differs"),
        ("object_pointcloud", "hoi_extrinsics", "conflicts with Raw"),
    ],
)
def test_rejected_feature_inputs(recording, tmp_path, field, damage, detail):
    import h5py

    path, _, config, _ = recording
    if field == "object_pointcloud":
        with h5py.File(path / "hoi.h5", "r+") as f:
            if damage == "missing_offsets":
                del f["template/offsets"]
            elif damage == "camera_sequence":
                timing = f["camera_timing"][:]
                timing["camera_sequence"][1] += 1
                f["camera_timing"][:] = timing
            elif damage == "hoi_extrinsics":
                f["base_from_camera"][1, 3] += 1
            else:
                f["object_valid"][1, 0] = False
    else:
        with h5py.File(path / "data.h5", "r+") as f:
            if damage == "empty":
                f["depth"][1] = 0
            elif damage == "arm_qpos":
                f[damage][1, 1] = np.nan
            elif damage == "hand_qpos":
                del f[damage]
            else:
                del f["meta"].attrs[damage]
    with pytest.raises(ValueError, match=f"all Raw episodes rejected.*{detail}"):
        export_zarr(
            path,
            tmp_path / "bad.zarr",
            fields=[field],
            processing=ExportConfig(
                pointcloud=config.pointcloud, table_plane_abcd=(0, 0, 1, 0)
            ),
        )


def test_rgb_cache_uses_source_sequence_and_current_calibration(recording):
    from dataclasses import replace

    _, rows, config, camera = recording
    builder = ObservationBuilder(SimpleNamespace(observation_fields=("rgb",)), config)
    builder.configure_camera(camera)
    first = builder.project(rows[0])["rgb"]
    assert builder.project(rows[0])["rgb"] is first and not first.flags.writeable
    second = builder.project(rows[1])["rgb"]
    assert not np.array_equal(first, second)
    builder.configure_camera(
        replace(camera, color=replace(camera.color, distortion_model="none"))
    )
    np.testing.assert_array_equal(
        builder.project(rows[1])["rgb"], rows[1].camera["rgb"]
    )
    assert not np.array_equal(second, rows[1].camera["rgb"])


def test_joint_only_export_avoids_camera_hoi_and_geometry(recording, tmp_path, monkeypatch):
    from dexmani_real.perception import features

    path, _, config, _ = recording

    def unexpected(*args, **kwargs):
        pytest.fail("joint-only policy accessed an unrelated resource")

    monkeypatch.setattr(RawReader, "hoi_file", property(unexpected))
    monkeypatch.setattr(RawReader, "iter_rgb_frames", unexpected)
    monkeypatch.setattr(RawReader, "read_camera", unexpected)
    for name in ("ArmFK", "HandFK", "HandPointCloud"):
        monkeypatch.setattr(features, name, unexpected)
    ObservationBuilder(SimpleNamespace(observation_fields=("joint_state",)), config)
    export_zarr(path, tmp_path / "joints.zarr", processing=ExportConfig(), fields=["joint_state"])


@pytest.fixture
def annotation_task(recording, tmp_path):
    import h5py

    path, _, _, _ = recording
    task = tmp_path / "assets"
    (task / "hoi").mkdir(parents=True)
    with h5py.File(path / "hoi.h5") as saved:
        group = saved["template"]
        np.savez(task / "hoi/template.npz", object_names=group["object_names"].asstr()[:].astype(str),
                 offsets=group["offsets"][:], points_local=group["points_local"][:])
    return task


def test_existing_annotation_reuse_without_backend(recording, annotation_task, monkeypatch):
    import sys

    from dexmani_real.config.perception import HOITrackingConfig
    from scripts.cordvip.annotate_episodes import annotate_episodes

    path, _, _, _ = recording
    stamp = (path / "hoi.h5").stat().st_mtime_ns
    monkeypatch.setitem(sys.modules, "cordvip_geometry", None)
    annotate_episodes([path], annotation_task, tracking_config=HOITrackingConfig(cutie_checkpoint="absent"))
    assert (path / "hoi.h5").stat().st_mtime_ns == stamp


def test_annotation_reuse_rejects_changed_task_points(recording, annotation_task):
    from dexmani_real.config.perception import HOITrackingConfig
    from dexmani_real.perception.hoi import load_task_template
    from scripts.cordvip.annotate_episodes import annotate_episodes

    path, _, _, _ = recording
    template = load_task_template(annotation_task)
    template["points_local"][0, 0] += 1
    np.savez(annotation_task / "hoi/template.npz", **template)
    with pytest.raises(ValueError, match="template/points_local"):
        annotate_episodes([path], annotation_task, tracking_config=HOITrackingConfig())


def test_annotation_records_direct_held_and_repaired_sources(recording, annotation_task, monkeypatch):
    import json
    import os
    import sys

    from dexmani_real.config.perception import HOITrackingConfig
    from scripts.cordvip import annotate_episodes as annotation

    path, _, _, camera = recording
    mesh = annotation_task / "cup/mesh/mesh_m.obj"
    mesh.parent.mkdir(parents=True)
    mesh.touch()
    os.link(mesh, mesh.with_name("mesh_tracking.obj"))
    (annotation_task / "task.json").write_text('{"objects":[{"name":"cup"}]}')

    class Tracker:
        def __init__(self, *args, **kwargs):
            pass

        def initialize(self, frame, prompts):
            assert frame.source_sequence == 1
            return self.track(frame)

        def track(self, frame):
            pose = np.eye(4)
            pose[0, 3] = frame.source_sequence
            return SimpleNamespace(poses={} if frame.source_sequence in (2, 5) else {"cup": pose},
                                   failures={}, quality={"cup": {"mask_source": 1}})

        def refine_from_pose(self, name, frame, seed, stamp):
            assert frame.source_sequence == 2
            pose = np.eye(4)
            pose[0, 3] = 2
            return pose, {"mask_source": 0}

    monkeypatch.setitem(sys.modules, "cordvip_geometry", SimpleNamespace(
        SceneTracker=Tracker, RGBDFrame=SimpleNamespace(
            from_camera=lambda camera, data, **kwargs: SimpleNamespace(**kwargs, **data),
        ),
    ))
    monkeypatch.setattr(annotation, "prepare_tracking_config", lambda config, root, prompts: config)
    annotation.annotate_episodes([path], annotation_task, tracking_config=HOITrackingConfig(),
                                 repair_gaps=True, overwrite=True)
    with RawReader(path) as reader:
        saved = reader.hoi_file
        settings = json.loads(saved.attrs["tracking_config"])
        assert settings["offline_backtrack"] == {"cup": [2]}
        assert settings["short_hold"]["held_rows"] == {"4": 4}
        assert saved["object_valid"][:].all()
        np.testing.assert_equal(saved["quality/mask_source"][:, 0], [1, 0, 1, 1, np.nan])
        np.testing.assert_array_equal(saved["object_pose_camera"][:, 0, 0, 3], [1, 2, 3, 4, 4])
        np.testing.assert_array_equal(saved["camera_timing"]["camera_sequence"], [1, 2, 3, 4, 5])
        expected = saved["template/points_local"][()] + [2, 0, 0]
        transform = camera.T_xarm_base_from_color
        np.testing.assert_allclose(saved["object_pointcloud"][1], expected @ transform[:3, :3].T + transform[:3, 3],
                                   atol=1e-6)
