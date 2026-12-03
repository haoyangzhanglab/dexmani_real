import unittest

import numpy as np

from dexmani_real.config.teleop import HandRetargetingConfig
from dexmani_real.teleop.retargeting.filtering import (
    HandLandmarkFilter,
    OneEuroFilter,
)
from dexmani_real.teleop.retargeting.landmarks import FINGER_CHAINS, HandGeometryRejected


def make_hand(angle: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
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
    return points, bone_lengths


class OneEuroFilterTests(unittest.TestCase):
    def test_hand_filter_is_opt_in_for_legacy_configs(self):
        config = HandRetargetingConfig()
        config.validate()
        self.assertEqual(config.landmark_filter, "none")

    def test_unknown_filter_mode_is_rejected(self):
        config = HandRetargetingConfig(landmark_filter="unknown")
        with self.assertRaises(ValueError):
            config.validate()

    def test_first_sample_is_not_delayed(self):
        filter_ = OneEuroFilter()
        value = np.array([1.0, -2.0, 0.5])
        output, state = filter_.propose(value, timestamp_ns=1_000_000_000, previous=None)
        np.testing.assert_array_equal(output, value)
        self.assertEqual(state.timestamp_ns, 1_000_000_000)

    def test_filter_uses_actual_timestamp_interval(self):
        filter_ = OneEuroFilter(min_cutoff_hz=1.0, beta=0.0)
        first = np.array([0.0])
        second = np.array([1.0])
        _, state = filter_.propose(first, timestamp_ns=1_000_000_000, previous=None)
        short_dt, _ = filter_.propose(
            second, timestamp_ns=1_010_000_000, previous=state
        )
        long_dt, _ = filter_.propose(
            second, timestamp_ns=1_100_000_000, previous=state
        )
        self.assertLess(short_dt[0], long_dt[0])

    def test_beta_increases_cutoff_during_fast_motion(self):
        slow = OneEuroFilter(min_cutoff_hz=1.0, beta=0.0)
        adaptive = OneEuroFilter(min_cutoff_hz=1.0, beta=0.05)
        initial = np.array([0.0])
        target = np.array([1.0])
        _, slow_state = slow.propose(
            initial, timestamp_ns=1_000_000_000, previous=None
        )
        _, adaptive_state = adaptive.propose(
            initial, timestamp_ns=1_000_000_000, previous=None
        )
        slow_output, _ = slow.propose(
            target, timestamp_ns=1_016_000_000, previous=slow_state
        )
        adaptive_output, _ = adaptive.propose(
            target, timestamp_ns=1_016_000_000, previous=adaptive_state
        )
        self.assertGreater(adaptive_output[0], slow_output[0])

    def test_rejects_non_monotonic_timestamp(self):
        filter_ = OneEuroFilter()
        _, state = filter_.propose(
            np.array([0.0]), timestamp_ns=2_000_000_000, previous=None
        )
        with self.assertRaises(HandGeometryRejected):
            filter_.propose(
                np.array([1.0]), timestamp_ns=2_000_000_000, previous=state
            )


class HandLandmarkFilterTests(unittest.TestCase):
    def make_filter(self):
        return HandLandmarkFilter(
            min_cutoff_hz=1.0,
            beta=0.05,
            derivative_cutoff_hz=1.0,
        )

    def test_reconstruction_preserves_calibrated_finger_bone_lengths(self):
        points, lengths = make_hand()
        filter_ = self.make_filter()
        output, state = filter_.propose(
            points, lengths, timestamp_ns=1_000_000_000, sequence_id=1
        )
        segments = np.diff(output[FINGER_CHAINS], axis=1)
        actual = np.linalg.norm(segments, axis=2)
        np.testing.assert_allclose(actual, lengths, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(output[0], np.zeros(3), atol=0.0)
        self.assertEqual(state.sequence_id, 1)

    def test_direction_filter_reduces_single_step_angle(self):
        filter_ = self.make_filter()
        first, lengths = make_hand(0.0)
        second, _ = make_hand(0.8)
        initial, state = filter_.propose(
            first, lengths, timestamp_ns=1_000_000_000, sequence_id=1
        )
        filter_.commit(state)
        filtered, next_state = filter_.propose(
            second, lengths, timestamp_ns=1_016_000_000, sequence_id=2
        )
        raw_vector = second[FINGER_CHAINS[1, 1]] - second[FINGER_CHAINS[1, 0]]
        filtered_vector = filtered[FINGER_CHAINS[1, 1]] - filtered[FINGER_CHAINS[1, 0]]
        initial_vector = initial[FINGER_CHAINS[1, 1]] - initial[FINGER_CHAINS[1, 0]]
        raw_angle = np.arccos(np.clip(
            np.dot(raw_vector, initial_vector)
            / (np.linalg.norm(raw_vector) * np.linalg.norm(initial_vector)),
            -1.0, 1.0,
        ))
        filtered_angle = np.arccos(np.clip(
            np.dot(filtered_vector, initial_vector)
            / (np.linalg.norm(filtered_vector) * np.linalg.norm(initial_vector)),
            -1.0, 1.0,
        ))
        self.assertLess(filtered_angle, raw_angle)
        self.assertEqual(next_state.timestamp_ns, 1_016_000_000)

    def test_duplicate_sequence_does_not_advance_state(self):
        points, lengths = make_hand()
        filter_ = self.make_filter()
        first, state = filter_.propose(
            points, lengths, timestamp_ns=1_000_000_000, sequence_id=7
        )
        filter_.commit(state)
        duplicate = points.copy()
        duplicate[1] += 0.01
        repeated, repeated_state = filter_.propose(
            duplicate, lengths, timestamp_ns=1_050_000_000, sequence_id=7
        )
        np.testing.assert_array_equal(repeated, first)
        self.assertIs(repeated_state, state)
        self.assertEqual(repeated_state.timestamp_ns, 1_000_000_000)

    def test_state_advances_only_after_explicit_commit(self):
        points, lengths = make_hand()
        filter_ = self.make_filter()
        _, candidate = filter_.propose(
            points, lengths, timestamp_ns=1_000_000_000, sequence_id=1
        )
        self.assertIsNone(filter_.state)
        filter_.commit(candidate)
        self.assertIs(filter_.state, candidate)
        filter_.reset()
        self.assertIsNone(filter_.state)

    def test_new_sequence_requires_monotonic_receive_time(self):
        points, lengths = make_hand()
        filter_ = self.make_filter()
        _, candidate = filter_.propose(
            points, lengths, timestamp_ns=1_000_000_000, sequence_id=1
        )
        filter_.commit(candidate)
        with self.assertRaises(HandGeometryRejected):
            filter_.propose(
                points, lengths, timestamp_ns=999_000_000, sequence_id=2
            )

    def test_rejects_invalid_landmarks_and_calibration(self):
        points, lengths = make_hand()
        filter_ = self.make_filter()
        with self.assertRaises(HandGeometryRejected):
            filter_.propose(
                np.zeros((20, 3)), lengths,
                timestamp_ns=1_000_000_000, sequence_id=1,
            )
        with self.assertRaises(HandGeometryRejected):
            filter_.propose(
                points, np.zeros((5, 3)),
                timestamp_ns=1_000_000_000, sequence_id=1,
            )


if __name__ == "__main__":
    unittest.main()
