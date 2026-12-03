import numpy as np
import pytest

from dexmani_real.config.teleop import HandRetargetingConfig
from dexmani_real.geometry.hand import (
    FINGER_CHAINS,
    HandGeometryRejected,
    prepare_landmarks,
)
from dexmani_real.teleop.retargeting.filtering import (
    HandLandmarkFilter,
    OneEuroFilter,
)
from dexmani_real.teleop.retargeting.landmarks import HandCalibration


def make_hand(angle: float = 0.0) -> tuple[np.ndarray, HandCalibration]:
    points = np.zeros((21, 3), dtype=np.float64)
    bases = np.array([
        [-0.035, 0.035, 0.010],
        [0.035, 0.035, 0.010],
        [0.015, 0.010, 0.045],
        [-0.010, -0.020, 0.040],
        [-0.035, -0.045, 0.025],
    ])
    bone_lengths = np.tile(np.array([0.030, 0.024, 0.018]), (5, 1))
    for finger, chain in enumerate(FINGER_CHAINS):
        points[chain[0]] = bases[finger]
        for segment in range(1, 4):
            direction = np.array([
                np.sin(angle + 0.02 * finger),
                0.05 * (finger - 2),
                np.cos(angle + 0.02 * finger),
            ])
            direction /= np.linalg.norm(direction)
            points[chain[segment]] = (
                points[chain[segment - 1]]
                + bone_lengths[finger, segment - 1] * direction
            )
    return points, HandCalibration(bone_lengths, float(np.linalg.norm(points[5] - points[17])))


def test_filter_config():
    assert HandRetargetingConfig().landmark_filter == "none"
    with pytest.raises(ValueError):
        HandRetargetingConfig(landmark_filter="unknown").validate()


@pytest.mark.parametrize("beta", [0.0, 0.2])
def test_irregular_steps_match_scalar_recurrence(beta):
    values = [0.0, 1.0, -0.4, -0.41]
    stamps = [1, 13_000_001, 75_000_001, 93_000_001]
    filt = OneEuroFilter(min_cutoff_hz=0.8, derivative_cutoff_hz=2.0, beta=beta)
    state = None
    y, derivative = values[0], 0.0
    for i, (x, stamp) in enumerate(zip(values, stamps, strict=True)):
        state = filt.propose(np.array([x]), timestamp_ns=stamp, previous=state)
        if i:
            dt = (stamp - stamps[i - 1]) / 1e9
            gain = 1 / (1 + 1 / (2 * np.pi * 2 * dt))
            derivative += gain * ((x - values[i - 1]) / dt - derivative)
            gain = 1 / (1 + 1 / (2 * np.pi * (0.8 + beta * abs(derivative)) * dt))
            y += gain * (x - y)
        assert state.filtered[0] == pytest.approx(y, abs=1e-13)
        assert state.derivative[0] == pytest.approx(derivative, abs=1e-12)


def test_high_speed_adaptation_and_long_gap_reset():
    fixed, adaptive = OneEuroFilter(beta=0), OneEuroFilter(beta=0.2)
    first = fixed.propose(np.array([1.0]), timestamp_ns=1, previous=None)
    moved = adaptive.propose(np.array([2.0]), timestamp_ns=80_000_001, previous=first)
    baseline = fixed.propose(np.array([2.0]), timestamp_ns=80_000_001, previous=first)
    assert baseline.filtered[0] < moved.filtered[0] < 2.0
    fresh = adaptive.propose(np.array([-3.0]), timestamp_ns=800_000_001, previous=moved)
    np.testing.assert_array_equal(fresh.filtered, [-3.0])
    np.testing.assert_array_equal(fresh.derivative, [0.0])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_signal(value):
    with pytest.raises(HandGeometryRejected):
        OneEuroFilter().propose(np.array([value]), timestamp_ns=1, previous=None)


@pytest.mark.parametrize("stamp", [None, 0, -3, np.inf, np.nan, 10.5])
def test_invalid_clock(stamp):
    with pytest.raises(HandGeometryRejected):
        OneEuroFilter().propose(np.zeros(1), timestamp_ns=stamp, previous=None)


def test_hand_topology_and_direction_response():
    hand, cal = make_hand(0.3)
    hand = prepare_landmarks(hand)
    filt = HandLandmarkFilter(OneEuroFilter())
    first = filt.propose(hand, cal, timestamp_ns=2, sequence_id=1)
    np.testing.assert_allclose(first.landmarks, hand, atol=1e-12)
    assert filt.state is None
    filt.commit(first)
    other, _ = make_hand(0.9)
    other[5:9] += [0.01, 0.001, 0]
    other[17:21] += [0, 0.002, 0]
    other = prepare_landmarks(other)
    candidate = filt.propose(other, cal, timestamp_ns=40_000_002, sequence_id=3)
    p = candidate.landmarks
    np.testing.assert_array_equal(p[0], np.zeros(3))
    np.testing.assert_allclose(prepare_landmarks(p), p, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(p[FINGER_CHAINS[:, 0]], axis=1), candidate.base_length_state.filtered)
    np.testing.assert_allclose(np.linalg.norm(np.diff(p[FINGER_CHAINS], axis=1), axis=2), cal.bone_lengths)
    assert np.linalg.norm((p[8] - p[7]) - (hand[8] - hand[7])) < np.linalg.norm(
        (other[8] - other[7]) - (hand[8] - hand[7])
    )
    assert filt.state is first


def test_packet_identity_and_reset():
    p, cal = make_hand()
    filt = HandLandmarkFilter(OneEuroFilter())
    state = filt.propose(p, cal, timestamp_ns=100, sequence_id=30)
    filt.commit(state)
    assert filt.propose(p, cal, timestamp_ns=100, sequence_id=30) is state
    for seq, stamp in [(29, 101), (31, 99), (31, 100), (30, 101), (30, np.nan), (0, 101)]:
        with pytest.raises(HandGeometryRejected):
            filt.propose(p, cal, timestamp_ns=stamp, sequence_id=seq)
        assert filt.state is state
    filt.reset()
    assert filt.state is None
    assert filt.propose(p, cal, timestamp_ns=101, sequence_id=1).sequence_id == 1


def test_antipodal_half_step_rejects_without_committing():
    p, cal = make_hand()
    p = prepare_landmarks(p)
    filt = HandLandmarkFilter(OneEuroFilter(min_cutoff_hz=1 / (2 * np.pi * 0.1), beta=0))
    state = filt.propose(p, cal, timestamp_ns=1, sequence_id=1)
    filt.commit(state)
    opposite = p.copy()
    opposite[4] = 2 * p[3] - p[4]
    with pytest.raises(HandGeometryRejected, match="degenerate"):
        filt.propose(opposite, cal, timestamp_ns=100_000_001, sequence_id=2)
    assert filt.state is state


@pytest.mark.parametrize("invalid", [np.nan, np.inf, 0.0])
def test_calibration_admission(invalid):
    config = HandRetargetingConfig()
    with pytest.raises(HandGeometryRejected):
        HandCalibration(np.full((5, 3), 0.02), invalid)
    with pytest.raises(HandGeometryRejected):
        HandCalibration(np.full((5, 3), invalid), 0.06)
    samples = np.full((config.calibration_samples, 16), 0.02)
    samples[0, 15] = invalid
    with pytest.raises(HandGeometryRejected):
        HandCalibration.from_measurements(samples, config)


@pytest.mark.parametrize("invalid", [0.0, np.nan, np.inf])
def test_nonfinite_or_short_hand_bone(invalid):
    hand, cal = make_hand()
    hand[4] = hand[3] + invalid
    with pytest.raises(HandGeometryRejected):
        HandLandmarkFilter(OneEuroFilter()).propose(hand, cal, timestamp_ns=1, sequence_id=1)


def test_wrong_topology():
    hand, cal = make_hand()
    with pytest.raises(HandGeometryRejected):
        HandLandmarkFilter(OneEuroFilter()).propose(hand[1:], cal, timestamp_ns=1, sequence_id=1)
