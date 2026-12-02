from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.perception.annotation import repair_short_gaps

SEQUENCES = [11, 13, 14, 18]
TIMES = np.array([100, 150, 230, 360]) * 1_000_000


@pytest.fixture
def repair(monkeypatch):
    # Use the vendored RGBDFrame adapter without installing tracking models.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "third_party/cordvip_geometry/src"))

    def run(refine, *, times=TIMES, fresh=(True,) * 4, starts=(0,)):
        valid = np.array([[True, True], [False, True], [False, True], [True, True]])
        poses = np.tile(np.eye(4, dtype="f4"), (4, 2, 1, 1))
        poses[:, 1, 1, 3] = 0.2
        poses[-1, 0, 0, 3] = 0.03
        initial = poses.copy()
        quality = [({"anchor": i}, {"tray": i}) for i in range(4)]
        camera = CameraSnapshot(None, CameraIntrinsics(2, 2, 1, 1, 0, 0, "none", (0,) * 5), 0.001, None)
        reader = SimpleNamespace(iter_rgb_frames=lambda: iter(np.zeros((4, 2, 2, 3), "u1")))
        repaired = repair_short_gaps(
            reader, SimpleNamespace(refine_from_pose=refine), ["cube", "tray"], poses,
            {"camera_sequence": np.array(SEQUENCES), "camera_ns": times}, quality, valid, np.array(fresh),
            camera=camera, depth=np.zeros((4, 2, 2), "u2"), segment_starts=np.array(starts),
        )
        # Neither anchor, nor the continuously observed tray, may be replaced.
        np.testing.assert_array_equal(poses[[0, 3]], initial[[0, 3]])
        np.testing.assert_array_equal(poses[:, 1], initial[:, 1])
        assert valid[[0, 3]].all() and valid[:, 1].all()
        assert [q[1] for q in quality] == [{"tray": i} for i in range(4)]
        assert [quality[i][0] for i in (0, 3)] == [{"anchor": 0}, {"anchor": 3}]
        return repaired, poses[:, 0], valid[:, 0], [q[0] for q in quality]

    return run


@pytest.mark.parametrize(("direction", "order"), [(1, [1, 2]), (-1, [2, 1])], ids=["forward", "backward"])
def test_refine_two_frames_from_adjacent_seeds(repair, direction, order):
    def refine(name, frame, seed, seed_ns):
        assert name == "cube"
        row = SEQUENCES.index(frame.source_sequence)
        assert frame.timestamp_ns == TIMES[row]
        if direction == 1 and seed_ns == TIMES[-1]:
            return None  # Force the forward pass.
        adjacent = row - direction
        assert seed_ns == TIMES[adjacent]
        assert seed[0, 3] == pytest.approx(adjacent * 0.01)
        pose = np.eye(4, dtype="f4")
        pose[0, 3] = row * 0.01
        return pose, {"refined": row}

    repaired, poses, valid, quality = repair(refine)
    assert repaired == {"cube": [SEQUENCES[i] for i in order]}
    assert valid.all()
    np.testing.assert_allclose(poses[:, 0, 3], np.arange(4) * 0.01)
    assert quality[1:3] == [{"refined": 1}, {"refined": 2}]


def test_forward_pass_joins_partial_backward_repair(repair):
    attempts = []

    def refine(name, frame, seed, seed_ns):
        attempts.append((frame.source_sequence, seed_ns))
        if seed_ns == TIMES[2]:
            return None
        return seed.copy(), {"seed_ns": seed_ns}

    repaired, _, valid, quality = repair(refine)
    assert attempts == [(14, TIMES[3]), (13, TIMES[2]), (13, TIMES[0])]
    assert repaired == {"cube": [14, 13]} and valid.all()
    assert quality[1:3] == [{"seed_ns": TIMES[0]}, {"seed_ns": TIMES[3]}]


def test_rejected_rotation_never_becomes_seed(repair):
    attempts = []

    def refine(name, frame, seed, seed_ns):
        attempts.append((frame.source_sequence, seed_ns))
        flipped = np.diag([-1, -1, 1, 1])
        return flipped, {"refined": True}

    repaired, poses, valid, quality = repair(refine)
    assert attempts == [(14, TIMES[3]), (13, TIMES[0])]
    assert repaired == {}
    assert not valid[1:3].any()
    np.testing.assert_array_equal(poses[1:3], np.tile(np.eye(4), (2, 1, 1)))
    assert quality[1:3] == [{"anchor": 1}, {"anchor": 2}]


@pytest.mark.parametrize("limits", [
    {"times": TIMES + [0, 0, 0, 1_000_000_000]}, {"fresh": (True, False, False, True)}, {"starts": (0, 2)},
], ids=["expired", "stale_sources", "split"])
def test_ineligible_frames_are_not_refined(repair, limits):
    refine = Mock()
    repaired, _, valid, _ = repair(refine, **limits)
    refine.assert_not_called()
    assert repaired == {}
    assert not valid[1:3].any()
