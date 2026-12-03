import unittest

import numpy as np

from dexmani_real.config.teleop import HandRetargetingConfig
from dexmani_real.teleop.retargeting.filtering import (
    HandLandmarkFilter,
    OneEuroFilter,
)
from dexmani_real.teleop.retargeting.landmarks import (
    FINGER_CHAINS,
    HandCalibration,
    HandGeometryRejected,
)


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


class SignalBoundaryTests(unittest.TestCase):
    def test_irregular_steps_match_the_scalar_recurrence(self):
        values = [0., 1., -.4, -.41]
        stamps = [1, 13_000_001, 75_000_001, 93_000_001]
        for beta in (0., .2):
            f = OneEuroFilter(min_cutoff_hz=.8, derivative_cutoff_hz=2., beta=beta)
            previous = None
            y, derivative = values[0], 0.
            for i, (x, t) in enumerate(zip(values, stamps)):
                actual, previous = f.propose(np.array([x]), timestamp_ns=t, previous=previous)
                if i:
                    dt = (t-stamps[i-1])/1e9
                    gain = 1 / (1 + 1/(2*np.pi*2.*dt))
                    derivative += gain * ((x-values[i-1])/dt - derivative)
                    gain = 1 / (1 + 1/(2*np.pi*(.8+beta*abs(derivative))*dt))
                    y += gain*(x-y)
                self.assertAlmostEqual(float(actual[0]), y, places=13)
                self.assertAlmostEqual(float(previous.derivative[0]), derivative, places=12)

    def test_long_gap_starts_at_measurement_with_zero_velocity(self):
        f = OneEuroFilter()
        _, a = f.propose(np.array([1.]), timestamp_ns=1, previous=None)
        _, b = f.propose(np.array([2.]), timestamp_ns=80_000_001, previous=a)
        x, c = f.propose(np.array([-3.]), timestamp_ns=800_000_001, previous=b)
        np.testing.assert_equal(x, [-3.])
        np.testing.assert_equal(c.derivative, [0.])
        self.assertGreater(b.derivative[0], 0)

    def test_nonfinite_signal_and_clock_boundaries(self):
        f = OneEuroFilter()
        for x in (np.nan, np.inf, -np.inf):
            with self.subTest(x=x), self.assertRaises(HandGeometryRejected):
                f.propose(np.array([x]), timestamp_ns=1, previous=None)
        for t in (None, 0, -3, np.inf, np.nan, 10.5):
            with self.subTest(t=t), self.assertRaises(HandGeometryRejected):
                f.propose(np.array([0.]), timestamp_ns=t, previous=None)

    def test_first_frame_preserves_hts_topology_and_mcp_geometry(self):
        from dexmani_real.teleop.retargeting.landmarks import prepare_landmarks

        hand, lengths = make_hand(.3)
        hand = prepare_landmarks(hand)
        filt = HandLandmarkFilter()
        p, _ = filt.propose(hand, lengths, timestamp_ns=2, sequence_id=1)
        np.testing.assert_allclose(p, hand, atol=1e-12)
        other, _ = make_hand(.9)
        other[5:9] += [.01, .001, 0]
        other[17:21] += [0, .002, 0]
        _, state = filt.propose(hand, lengths, timestamp_ns=2, sequence_id=1)
        filt.commit(state)
        p, state = filt.propose(prepare_landmarks(other), lengths, timestamp_ns=40_000_002, sequence_id=3)
        np.testing.assert_allclose(prepare_landmarks(p), p, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(p[FINGER_CHAINS[:, 0]], axis=1),
                                   state.base_length_state.filtered, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(np.diff(p[FINGER_CHAINS], axis=1), axis=2), lengths)

    def test_antipodal_half_step_rejects_without_committing(self):
        from dexmani_real.teleop.retargeting.landmarks import prepare_landmarks
        p, lengths = make_hand()
        p = prepare_landmarks(p)
        filt = HandLandmarkFilter(min_cutoff_hz=1/(2*np.pi*.1), beta=0)
        _, state = filt.propose(p, lengths, timestamp_ns=1, sequence_id=1)
        filt.commit(state)
        opposite = p.copy()
        opposite[4] = 2*p[3]-p[4]
        with self.assertRaisesRegex(HandGeometryRejected, 'degenerate'):
            filt.propose(opposite, lengths, timestamp_ns=100_000_001, sequence_id=2)
        self.assertIs(filt.state, state)

    def test_packet_rewind_requires_reset(self):
        p, lengths = make_hand()
        filt = HandLandmarkFilter()
        _, state = filt.propose(p, lengths, timestamp_ns=100, sequence_id=30)
        filt.commit(state)
        for n, t in [(29, 101), (31, 99), (31, 100), (30, np.nan)]:
            with self.assertRaises(HandGeometryRejected):
                filt.propose(p, lengths, timestamp_ns=t, sequence_id=n)
            self.assertIs(filt.state, state)
        filt.reset()
        _, fresh = filt.propose(p, lengths, timestamp_ns=101, sequence_id=1)
        self.assertEqual(fresh.sequence_id, 1)

    def test_invalid_calibration_cannot_disable_palm_admission(self):
        config = HandRetargetingConfig()
        for invalid in (np.nan, np.inf, 0.):
            with self.assertRaises(HandGeometryRejected):
                HandCalibration(np.full((5, 3), .02), invalid)
            samples = np.full((config.calibration_samples, 16), .02)
            samples[0, 15] = invalid
            with self.assertRaises(HandGeometryRejected):
                HandCalibration.from_measurements(samples, config)

    def test_nonfinite_or_short_hand_bone(self):
        hand, lengths = make_hand()
        for value in (0., np.nan, np.inf):
            p = hand.copy()
            p[4] = p[3] + value
            with self.assertRaises(HandGeometryRejected):
                HandLandmarkFilter().propose(p, lengths, timestamp_ns=1, sequence_id=1)


if __name__ == "__main__":
    unittest.main()
