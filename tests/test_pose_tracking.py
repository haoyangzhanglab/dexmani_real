from pathlib import Path

import numpy as np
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


def test_cutie_episode_reset_clears_cached_frame():
    from cordvip_geometry.cutie import CutieAdapter

    class Features:
        def __init__(self):
            self.frames = {0: object()}

        def delete(self, index):
            self.frames.pop(index, None)

    adapter = CutieAdapter.__new__(CutieAdapter)
    adapter.features = Features()
    adapter.frame_index = 0
    adapter.objects = {"old": object()}
    adapter.clear()
    assert not adapter.features.frames
    assert not adapter.objects
    assert adapter.frame_index == -1


def test_config_rejects_invalid_parameters():
    import pytest

    for kwargs in [
        {"track_refine_iter": 0},
        {"kf_measurement_noise_scale": 0},
        {"kalman_enabled": 1},
    ]:
        with pytest.raises(ValueError):
            TrackingConfig(**kwargs)


def test_rejected_pose_preserves_history_and_centered_acceptance(monkeypatch):
    from types import SimpleNamespace

    import cordvip_geometry.tracking as module

    scene = module.SceneTracker.__new__(module.SceneTracker)
    scene.config = TrackingConfig(recovery_enabled=False)
    scene.timestamp_ns = 1_100_000_000
    scene.source_sequence = 2
    scene.frame_dt_s = 0.1
    scene.source_frame_gap = 1
    scene.frame_index = 1
    scene.next_retry = {}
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
        begin_frame=lambda *a: None,
        track=lambda *a: (np.ones((8, 8), bool), (0, 0, 8, 8)),
    )
    scene._pose_geometry = lambda *a: (None, {}, True)
    candidate = original.copy()
    candidate[0, 3] = 0.01
    monkeypatch.setattr(module, "track_objects", lambda *a, **kw: {"object": candidate})
    monkeypatch.setattr(module, "pose_quality", lambda *a, **kw: ({}, "LOST"))
    rgb, depth, K = np.zeros((8, 8, 3), np.uint8), np.ones((8, 8)), np.eye(3)
    before = scene.motion_priors["object"].mean.copy()
    result = scene._estimate(rgb, depth, K)
    assert not result.valid["object"]
    np.testing.assert_array_equal(scene.motion_priors["object"].mean, before)
    assert scene.motion_priors["object"].timestamp_ns == 1_000_000_000
    assert scene.last_pose["object"][1] == 1_000_000_000
    monkeypatch.setattr(module, "pose_quality", lambda *a, **kw: ({}, "VALID"))
    accepted = []
    kalman_accept = scene.motion_priors["object"].accept

    def accept_centered(pose, stamp, state):
        accepted.append(pose.copy())
        kalman_accept(pose, stamp, state)

    monkeypatch.setattr(scene.motion_priors["object"], "accept", accept_centered)
    result = scene._estimate(rgb, depth, K)
    assert result.valid["object"]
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
