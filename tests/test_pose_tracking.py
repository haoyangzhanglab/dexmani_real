from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from cordvip_geometry.kalman import KalmanPose
from cordvip_geometry.tracking import TrackingConfig
from scipy.spatial.transform import Rotation

from dexmani_real.config.perception import HOITrackingConfig
from dexmani_real.perception.hoi import build_tracking_config

ROOT = Path(__file__).resolve().parents[1] / "third_party/FoundationPose-plus-plus"


def test_config():
    config = HOITrackingConfig()
    assert build_tracking_config(config) == TrackingConfig()
    assert config.kalman_enabled


def test_kalman_candidate_isolation_and_wrap():
    pose = np.eye(4)
    pose[2, 3] = 1
    pose[:3, :3] = Rotation.from_euler("z", 179, degrees=True).as_matrix()
    a = KalmanPose(ROOT, pose, 1_000_000_000, 0.05)
    b = KalmanPose(ROOT, pose, 1_000_000_000, 0.05)
    original = a.mean.copy()
    _, candidate = a.predict(1_100_000_000, np.array([0.01, 0.02]))
    np.testing.assert_array_equal(a.mean, original)
    pose[:3, :3] = Rotation.from_euler("z", -179, degrees=True).as_matrix()
    a.accept(pose, 1_100_000_000, candidate)
    assert abs(a.mean[5] - np.pi) < 0.1
    np.testing.assert_array_equal(b.mean, original)
    assert b.timestamp_ns == 1_000_000_000


def test_kalman_zero_rotation_and_variable_time():
    pose = np.eye(4)
    pose[2, 3] = 1
    k = KalmanPose(ROOT, pose, 1_000_000_000, 0.05)
    for stamp in [1_000_000_000, 1_020_000_000, 1_200_000_000]:
        predicted, candidate = k.predict(stamp)
        k.accept(predicted, stamp, candidate)
        assert np.isfinite(k.covariance).all()
        np.testing.assert_allclose(predicted, pose, atol=1e-8)


@pytest.mark.parametrize("frame_error", (False, True))
def test_cutie_releases_features_at_frame_end(monkeypatch, frame_error):
    import torch
    from cordvip_geometry.cutie import CutieAdapter

    class Features:
        def __init__(self):
            self.frames = {}

        def delete(self, index):
            del self.frames[index]

    as_tensor = torch.as_tensor
    monkeypatch.setattr(torch, "as_tensor", lambda rgb, **_: as_tensor(rgb))
    adapter = CutieAdapter.__new__(CutieAdapter)
    adapter.features = Features()
    adapter.objects = {"old": object()}
    context = pytest.raises(RuntimeError, match="frame failed") if frame_error else nullcontext()
    with context, adapter.frame(np.zeros((8, 8, 3), np.uint8), 6):
        assert adapter.image.shape == (3, 8, 8)
        adapter.features.frames[6] = object()
        if frame_error:
            raise RuntimeError("frame failed")
    assert not adapter.features.frames
    assert adapter.image is None
    assert "old" in adapter.objects
    adapter.clear()
    assert not adapter.objects


def test_config_rejects_invalid_parameters():
    import pytest

    for kwargs in [
        {"track_refine_iter": 0},
        {"kf_measurement_noise_scale": 0},
        {"kalman_enabled": 1},
        {"recovery_hypotheses": 0},
        {"mask_area_threshold_px": 0},
        {"max_center_l1_error_m": None},
    ]:
        with pytest.raises(ValueError):
            TrackingConfig(**kwargs)


def test_rejected_pose_preserves_history_and_centered_acceptance(monkeypatch):
    from types import SimpleNamespace

    import cordvip_geometry.tracking as module

    scene = module.SceneTracker.__new__(module.SceneTracker)
    scene.config = TrackingConfig()
    scene.timestamp_ns = 1_100_000_000
    scene.source_sequence = 2
    scene.frame_dt_s = 0.1
    scene.source_frame_gap = 1
    scene.frame_index = 1
    scene.recovering = set()
    scene.frame_cache = {}
    original = np.eye(4)
    original[2, 3] = 1
    # 网格局部原点不位于包围盒中心。
    object_from_center = np.eye(4)
    object_from_center[0, 3] = 0.1
    centered = original @ object_from_center
    scene.trackers = {
        "object": SimpleNamespace(
            object_from_center=object_from_center
        )
    }
    scene.last_pose = {"object": (original.copy(), 1_000_000_000)}
    scene.motion_priors = {"object": KalmanPose(ROOT, centered, 1_000_000_000, 0.05)}
    scene.cutie = SimpleNamespace(
        frame=lambda *a: nullcontext(),
        track=lambda *a: (np.ones((16, 16), bool), (0, 0, 16, 16)),
    )
    scene._pose_geometry = lambda *a: (None, {})
    candidate = original.copy()
    candidate[0, 3] = 0.01
    monkeypatch.setattr(module, "track_objects", lambda *a, **kw: {"object": candidate})
    monkeypatch.setattr(module, "pose_quality", lambda *a, **kw: ({}, "OCCLUDED"))
    rgb, depth, K = np.zeros((16, 16, 3), np.uint8), np.ones((16, 16)), np.array([[100., 0, -3.5], [0, 100., 7.5], [0, 0, 1]])
    before = scene.motion_priors["object"].mean.copy()
    result = scene._estimate(rgb, depth, K)
    assert "object" not in result.poses
    assert not scene.recovering
    np.testing.assert_array_equal(scene.motion_priors["object"].mean, before)
    assert scene.motion_priors["object"].timestamp_ns == 1_000_000_000
    assert scene.last_pose["object"][1] == 1_000_000_000
    monkeypatch.setattr(module, "pose_quality", lambda *a, **kw: ({"depth_fraction": .2}, "LOST"))
    accepted = []
    kalman_accept = scene.motion_priors["object"].accept

    def accept_centered(pose, stamp, state):
        accepted.append(pose.copy())
        kalman_accept(pose, stamp, state)

    monkeypatch.setattr(scene.motion_priors["object"], "accept", accept_centered)
    result = scene._estimate(rgb, depth, K)
    assert "object" in result.poses
    assert result.quality["object"]["depth_fraction"] == .2
    np.testing.assert_allclose(accepted[0], candidate @ object_from_center, atol=1e-7)
    np.testing.assert_allclose(
        scene.last_pose["object"][0], candidate, atol=1e-7
    )
    assert scene.motion_priors["object"].timestamp_ns == scene.timestamp_ns


def test_cutie_threshold_does_not_modify_recurrent_mask(monkeypatch):
    from types import SimpleNamespace

    import torch
    from cordvip_geometry.cutie import CutieAdapter

    monkeypatch.syspath_prepend(str(ROOT / "Cutie"))
    from cutie.inference.inference_core import InferenceCore

    core = InferenceCore.__new__(InferenceCore)
    core.object_manager = SimpleNamespace(tmp_id_to_obj={1: SimpleNamespace(id=1)})
    probabilities = torch.stack((torch.full((8, 8), 0.98), torch.full((8, 8), 0.02)))
    core.last_mask = probabilities[1:].unsqueeze(0)
    core.step = lambda *args, **kwargs: probabilities
    before = core.last_mask.clone()
    adapter = CutieAdapter.__new__(CutieAdapter)
    adapter.objects = {"object": core}
    adapter.frame_index = 1
    adapter.image = None
    mask, box = adapter.track("object")
    assert not mask.any() and box is None
    torch.testing.assert_close(core.last_mask, before)
    probabilities = torch.zeros((2, 40, 40))
    probabilities[0] = 1
    probabilities[0, 4:36, 18:22] = 0
    probabilities[1, 4:36, 18:22] = 1
    mask, box = adapter.track("object")
    assert mask.sum() == 128
    assert box == (18, 4, 22, 36)


@pytest.mark.parametrize("invalid", ["shape", "nonfinite", "homogeneous", "rotation", "behind"])
def test_invalid_tracking_pose_enters_recovery_without_committing(monkeypatch, invalid):
    from types import SimpleNamespace

    import cordvip_geometry.tracking as module

    scene = module.SceneTracker.__new__(module.SceneTracker)
    scene.config = TrackingConfig()
    scene.timestamp_ns = 1_100_000_000
    scene.frame_dt_s = .1
    scene.source_frame_gap = 1
    scene.frame_index = 1
    scene.frame_cache = {}
    scene.recovering = set()
    original = np.eye(4)
    original[2, 3] = 1
    scene.trackers = {"object": SimpleNamespace(object_from_center=np.eye(4))}
    scene.last_pose = {"object": (original.copy(), 1_000_000_000)}
    prior = KalmanPose(ROOT, original, 1_000_000_000, .05)
    scene.motion_priors = {"object": prior}
    before = prior.mean.copy()
    # 4 像素宽的物体具有充分观测，必须进入 refinement。
    mask = np.zeros((40, 40), bool)
    mask[4:36, 18:22] = True
    scene.cutie = SimpleNamespace(
        frame=lambda *a: nullcontext(), track=lambda n: (mask, (18, 4, 22, 36)),
    )
    pose = original.copy()
    if invalid == "shape":
        pose = pose[:3]
    elif invalid == "nonfinite":
        pose[0, 0] = np.nan
    elif invalid == "homogeneous":
        pose[3, 3] = 0
    elif invalid == "rotation":
        pose[0, 0] = 2
    else:
        pose[2, 3] = -1

    def track_objects(trackers, *args, seed_poses, **kwargs):
        np.testing.assert_allclose(seed_poses["object"], original)
        return {"object": pose}

    monkeypatch.setattr(module, "track_objects", track_objects)
    result = scene._estimate(
        np.zeros((40, 40, 3), np.uint8), np.ones((40, 40)),
        np.array([[100., 0, 19.5], [0, 100., 19.5], [0, 0, 1]]),
    )
    assert "object" not in result.poses
    assert scene.recovering == {"object"}
    assert "REACQUIRE" in result.failures["object"]
    assert scene.last_pose["object"][1] == prior.timestamp_ns == 1_000_000_000
    np.testing.assert_array_equal(scene.last_pose["object"][0], original)
    np.testing.assert_array_equal(prior.mean, before)


def test_kalman_constant_rotation_across_both_pitch_poles():
    for direction in (-1, 1):
        pose = np.eye(4)
        pose[2, 3] = 1
        kalman = KalmanPose(ROOT, pose, 1_000_000_000, 0.05)
        for index, angle in enumerate(range(2, 125, 2), 1):
            stamp = 1_000_000_000 + index * 33_333_333
            prediction, state = kalman.predict(stamp)
            pose[:3, :3] = Rotation.from_euler(
                "y", direction * angle, degrees=True
            ).as_matrix()
            if index > 1:
                error = Rotation.from_matrix(
                    prediction[:3, :3] @ pose[:3, :3].T
                ).magnitude()
                assert np.rad2deg(error) < 0.1
            kalman.accept(pose, stamp, state)


def test_euler_equivalent_branches_preserve_rotation():
    from cordvip_geometry.kalman import pose_vector

    for pitch in (-100, -90, -89, 89, 90, 100):
        reference = np.deg2rad([35, pitch, 70])
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", reference).as_matrix()
        angles = pose_vector(pose, reference)[3:]
        np.testing.assert_allclose(angles, reference, atol=1e-10)
        np.testing.assert_allclose(
            Rotation.from_euler("xyz", angles).as_matrix(), pose[:3, :3], atol=1e-10
        )


def test_gap_repair_respects_source_freshness_and_segment_boundaries(monkeypatch):
    from types import SimpleNamespace

    from scripts.cordvip import annotate_episodes as annotation

    rgb = np.zeros((8, 8, 3), np.uint8)
    reader = SimpleNamespace(iter_rgb_frames=lambda: iter([rgb] * 3))
    monkeypatch.setattr(
        annotation.RGBDFrame,
        "from_camera",
        lambda camera, data, **kwargs: SimpleNamespace(timestamp_ns=data["timestamp_ns"]),
    )
    tracker = SimpleNamespace(
        refine_from_pose=lambda name, frame, seed, stamp: (seed.copy(), {"mask_source": 0})
    )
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
            camera=None, depth=np.ones((3, 8, 8)), segment_starts=np.array(starts),
        )
        assert bool(valid[1, 0]) == repaired
        assert result == ({"object": [2]} if repaired else {})


def test_rgbtrack_recovery_preserves_masks_and_rejects_bad_candidates(monkeypatch):
    from types import SimpleNamespace

    import cordvip_geometry.tracking as module

    scene = module.SceneTracker.__new__(module.SceneTracker)
    scene.config = TrackingConfig()
    scene.backend_root = ROOT
    scene.recovering = set()
    scene.frame_cache = {}
    scene.frame_dt_s = 0.1
    scene.source_frame_gap = 1
    pose = np.eye(4)
    pose[2, 3] = 1
    offset = np.eye(4)
    offset[0, 3] = 0.2
    local_pose = pose @ np.linalg.inv(offset)
    stable_pose = local_pose.copy()
    stable_pose[0, 3] += 0.16
    expected = {"lost": local_pose, "stable": stable_pose}
    scene.last_pose = {n: (p.copy(), 1_000_000_000) for n, p in expected.items()}
    scene.motion_priors = {
        n: KalmanPose(ROOT, p @ offset, 1_000_000_000, 0.05) for n, p in expected.items()
    }
    stable_filter = scene.motion_priors["stable"]
    original_filter = scene.motion_priors["lost"]
    original_mean = original_filter.mean.copy()
    candidates = [local_pose.copy(), local_pose.copy(), local_pose.copy()]
    candidates[0][0, 3] += 0.3  # 中心不一致。
    calls, mask_calls = [], []

    def register(*args, **kwargs):
        calls.append(kwargs)
        candidate = candidates.pop(0)
        if not candidates:
            rejected = candidate.copy()
            rejected[1, 3] += 0.02  # 中心检查通过，但几何检查失败。
            return np.stack([rejected, candidate])
        return candidate[None]

    def unexpected_registration(*args, **kwargs):
        raise AssertionError("healthy object must not re-register")

    scene.trackers = {
        n: SimpleNamespace(object_from_center=offset,
                           register=register if n == "lost" else unexpected_registration)
        for n in scene.last_pose
    }
    mask = np.zeros((16, 32), bool)
    mask[:, :16] = True
    stable_mask = ~mask
    current_mask = mask.copy()

    def track(name):
        mask_calls.append((scene.frame_index, name))
        if name == "lost":
            return current_mask, (0, 0, 16, 16)
        return stable_mask, (16, 0, 32, 16)

    # 不提供 initialize 或 segmenter：恢复不能重置掩码或重新检测。
    scene.cutie = SimpleNamespace(frame=lambda *a: nullcontext(), track=track)
    scene._pose_geometry = lambda name, p, *a: (p, {})
    verdict = "VALID"
    monkeypatch.setattr(module, "pose_quality", lambda m, observed, rendered, *a: (
                            {}, "LOST" if m[:, 0].any() and (verdict == "LOST" or rendered[1, 3] > .01)
                            else "VALID"))
    def track_objects(trackers, *args, **kwargs):
        poses = {n: expected[n].copy() for n in trackers}
        if "lost" in poses:
            poses["lost"][0, 3] += .3
        return poses

    monkeypatch.setattr(module, "track_objects", track_objects)
    rgb, depth = np.zeros((16, 32, 3), np.uint8), np.ones((16, 32))
    K = np.array([[100., 0, 7.5], [0, 100., 7.5], [0, 0, 1]])

    def step(i, observed=depth):
        scene.frame_index = i
        scene.timestamp_ns = 1_000_000_000 + i * 100_000_000
        result = scene._estimate(rgb, observed, K)
        assert "stable" in result.poses
        assert "stable" not in scene.recovering
        assert scene.motion_priors["stable"] is stable_filter
        assert stable_filter.timestamp_ns == scene.timestamp_ns
        np.testing.assert_array_equal(result.poses["stable"], stable_pose)
        return result

    current_mask = np.zeros_like(mask)
    current_mask.flat[:40] = True
    assert "lost" not in step(1).poses
    assert not scene.recovering
    current_mask = mask
    missing_depth = depth.copy()
    missing_depth[:, :16] = 0
    assert "lost" not in step(2, missing_depth).poses
    assert not scene.recovering
    assert not calls
    assert "lost" not in step(3).poses  # 连续跟踪中心偏离，下一帧才尝试恢复。
    assert scene.recovering == {"lost"}
    assert "lost" not in step(4, missing_depth).poses
    assert scene.recovering == {"lost"}
    assert not calls
    assert "lost" not in step(5).poses  # 恢复注册成功，但中心不可信。
    verdict = "LOST"
    assert "lost" not in step(6).poses  # 中心通过，几何仍不通过。
    assert scene.last_pose["lost"][1] == 1_000_000_000
    np.testing.assert_array_equal(original_filter.mean, original_mean)
    verdict = "VALID"
    result = step(7)
    assert scene.motion_priors["lost"] is not original_filter
    assert scene.motion_priors["lost"].timestamp_ns == scene.timestamp_ns
    assert "lost" in result.poses
    assert "lost" not in scene.recovering
    np.testing.assert_allclose(result.poses["lost"], local_pose)
    assert result.quality["lost"]["center_l1_error_m"] < 1e-8
    assert len(calls) == 3
    for call in calls:
        assert call["hypothesis_count"] == 10
        assert call["iteration"] == 3
    assert len(mask_calls) == 14


def test_registration_rotation_sample_is_restored_on_failure():
    from types import SimpleNamespace

    import pytest
    import torch
    from cordvip_geometry.foundationpose import FoundationPoseTracker

    rotations = torch.eye(4).repeat(25, 1, 1)
    rotations[:, 0, 3] = torch.arange(25)
    before = rotations.clone()
    estimator = SimpleNamespace(rot_grid=rotations, pose_last=None)

    def fail(**kwargs):
        assert estimator.rot_grid.shape[0] == 10
        assert estimator.rot_grid[0, 0, 3] == 0
        assert estimator.rot_grid[-1, 0, 3] == 24
        assert kwargs["return_candidates"] is True
        assert kwargs["iteration"] == 3
        raise RuntimeError("inference failed")

    estimator.register = fail
    tracker = FoundationPoseTracker.__new__(FoundationPoseTracker)
    tracker.estimator = estimator
    tracker.object_from_center = np.eye(4)
    with pytest.raises(RuntimeError, match="inference failed"):
        tracker.register(None, None, None, None, hypothesis_count=10, iteration=3)
    assert estimator.rot_grid is rotations
    torch.testing.assert_close(rotations, before)


def test_partial_initialization_keeps_healthy_objects_and_resets_per_episode(monkeypatch):
    from types import SimpleNamespace

    import cordvip_geometry.tracking as module
    from cordvip_geometry.camera import RGBDFrame

    from dexmani_real.perception.hoi import track_hoi_frame

    scene = module.SceneTracker.__new__(module.SceneTracker)
    scene.config = TrackingConfig(kalman_enabled=False)
    good = np.eye(4)
    good[2, 3] = 1
    bad = good.copy()
    bad[0, 3] = .2
    calls, detections, initialized, tracked, resets = [], [], [], [], []

    def register(name):
        def run(*args, **kwargs):
            calls.append((scene.frame_index, name))
            if name == "late" and scene.frame_index == 1:
                return bad[None]
            return np.stack([bad] * 17 + [good])
        return run

    scene.trackers = {
        name: SimpleNamespace(register=register(name), object_from_center=np.eye(4))
        for name in ("healthy", "late")
    }
    mask = np.ones((16, 16), bool)

    def detect(rgb, names):
        detections.append(set(names))
        boxes = {n: (0, 0, 16, 16) for n in names
                 if n != "late" or scene.frame_index > 0}
        return boxes, {n: "no detection" for n in names if n not in boxes}

    def track(name):
        tracked.append(name)
        return mask, (0, 0, 16, 16)

    scene._detect_boxes = detect
    scene.segmenter = SimpleNamespace(segment_boxes=lambda rgb, boxes: dict.fromkeys(boxes, mask))
    scene.cutie = SimpleNamespace(
        clear=lambda: resets.append(True), frame=lambda *a: nullcontext(),
        initialize=lambda name, mask: initialized.append(name), track=track,
    )
    scene._pose_geometry = lambda name, p, *a: (p, {})
    monkeypatch.setattr(module, "pose_quality", lambda m, d, p, c: (
        {}, "VALID" if p[0, 3] == 0 else "LOST",
    ))
    monkeypatch.setattr(module, "track_objects", lambda trackers, *a, **kw: {
        name: good.copy() for name in trackers
    })
    template = {"object_names": np.array(["healthy", "late"])}
    prompts = {"healthy": "apple", "late": "bowl"}

    def step(index, initialize=False):
        frame = RGBDFrame(
            np.zeros((16, 16, 3), np.uint8), np.ones((16, 16)),
            np.array([[100., 0, 7.5], [0, 100., 7.5], [0, 0, 1]]),
            "none", (0.,) * 5, index + 1, (index + 1) * 100_000_000,
        )
        return track_hoi_frame(scene, frame, template, prompts, initialize=initialize)

    first = step(0, initialize=True)
    assert first.object_valid.tolist() == [True, False]
    assert np.isnan(first.object_pose_camera[1]).all()
    assert not step(1).valid
    assert scene.last_pose["healthy"][1] == 200_000_000
    assert not scene.recovering
    assert step(2).valid
    assert detections == [{"healthy", "late"}, {"late"}, {"late"}]
    assert calls == [(0, "healthy"), (1, "late"), (2, "late")]
    assert initialized == ["healthy", "late"]
    assert tracked == ["healthy", "healthy"]
    assert len(resets) == 1
    assert step(3, initialize=True).object_valid.tolist() == [True, False]
    assert set(scene.last_pose) == {"healthy"}
    assert len(resets) == 2


def test_hoi_reader_rejects_previous_episode_and_stale_publication(monkeypatch):
    import multiprocessing as mp
    from types import SimpleNamespace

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


def test_hoi_inflight_publication_after_episode_change_and_stop(monkeypatch):
    import multiprocessing as mp
    from types import SimpleNamespace

    import cordvip_geometry

    import dexmani_real.perception.hoi_worker as module
    from dexmani_real.config.perception import HOI_NUM_POINTS
    from dexmani_real.config.sensor import CameraConfig
    from dexmani_real.deployment.rollout import Rollout
    from dexmani_real.ipc.sensors import SensorChannels
    from dexmani_real.runtime.observation import check_hoi_status

    channels = SensorChannels(
        mp.get_context("spawn"), camera=CameraConfig(width=16, height=16), hoi=True,
    )
    rollout = Rollout.__new__(Rollout)
    rollout.sensors = SimpleNamespace(channels=channels)
    runtime = SimpleNamespace(execution=SimpleNamespace(hoi_max_age_s=.25))
    now = [1_000_000_000]
    monkeypatch.setattr(module.time, "monotonic_ns", lambda: now[0])
    monkeypatch.setattr(module.signal, "signal", lambda *args: None)
    monkeypatch.setattr(cordvip_geometry, "SceneTracker", lambda *args, **kwargs: object())
    camera = SimpleNamespace(
        color=SimpleNamespace(matrix=lambda: np.eye(3), distortion_model="none",
                              distortion_coeffs=(0.,) * 5),
        depth_scale_m=.001, T_xarm_base_from_color=np.eye(4),
    )
    cloud = np.ones((HOI_NUM_POINTS, 3), dtype=np.float32)
    monkeypatch.setattr(module, "transform_task_points", lambda *args: cloud)

    def publish_camera(index):
        channels.camera_ring.write(
            timestamp_ns=1_000_000_000 + index * 100_000_000,
            rgb=np.zeros((16, 16, 3), np.uint8), depth=np.ones((16, 16), np.uint16),
        )

    tracked = []

    def track(tracker, frame, template, prompts, *, initialize):
        now[0] = int(frame.timestamp_ns)
        tracked.append((frame.source_sequence, initialize))
        if frame.source_sequence == 1:
            rollout._request_hoi(2)
        if frame.source_sequence < 3:
            publish_camera(frame.source_sequence + 1)
        else:
            rollout._request_hoi(0)
            channels.is_running.value = False
        return SimpleNamespace(valid=True, object_pose_camera=None)

    monkeypatch.setattr(module, "track_hoi_frame", track)
    statuses = []
    write = channels.hoi_ring.write

    def publish(**data):
        write(**data)
        statuses.append((int(data["episode_id"]), check_hoi_status(channels, runtime)))

    monkeypatch.setattr(channels.hoi_ring, "write", publish)
    rollout._request_hoi(1)
    publish_camera(1)
    module.run_hoi_worker(channels, camera, {}, {}, {}, TrackingConfig())
    assert tracked == [(1, True), (2, True), (3, False)]
    assert statuses == [(1, ["hoi_unavailable"]), (2, []), (2, ["hoi_unavailable"])]
