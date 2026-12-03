"""Timestamp-aware One Euro filtering for calibrated Quest hand landmarks."""

from dataclasses import dataclass

import numpy as np

from dexmani_real.teleop.retargeting.landmarks import (
    BONE_PARENTS,
    FINGER_CHAINS,
    HandGeometryRejected,
    prepare_landmarks,
)


@dataclass(frozen=True)
class OneEuroState:
    timestamp_ns: int
    raw: np.ndarray
    filtered: np.ndarray
    derivative: np.ndarray


@dataclass(frozen=True)
class HandLandmarkFilterState:
    timestamp_ns: int
    sequence_id: int | None
    direction_state: OneEuroState
    base_length_state: OneEuroState
    landmarks: np.ndarray


# A fresh landmark packet after a tracking-sized gap starts a new signal.
MAX_SAMPLE_GAP_NS = 500_000_000


class OneEuroFilter:
    """Vectorized causal One Euro filter with externally committed state."""

    def __init__(
        self,
        *,
        min_cutoff_hz: float = 1.0,
        beta: float = 0.05,
        derivative_cutoff_hz: float = 1.0,
    ):
        values = (min_cutoff_hz, beta, derivative_cutoff_hz)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("One Euro parameters must be finite")
        if min_cutoff_hz <= 0 or derivative_cutoff_hz <= 0 or beta < 0:
            raise ValueError("One Euro cutoffs must be positive and beta non-negative")
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.beta = float(beta)
        self.derivative_cutoff_hz = float(derivative_cutoff_hz)

    @staticmethod
    def _alpha(cutoff_hz: np.ndarray | float, dt_s: float):
        tau = 1.0 / (2.0 * np.pi * cutoff_hz)
        return 1.0 / (1.0 + tau / dt_s)

    def propose(
        self,
        value: np.ndarray,
        *,
        timestamp_ns: int,
        previous: OneEuroState | None,
    ) -> tuple[np.ndarray, OneEuroState]:
        """Compute a filtered value without mutating the committed filter state."""
        current = np.asarray(value, dtype=np.float64)
        if current.size == 0 or not np.isfinite(current).all():
            raise HandGeometryRejected("One Euro input must be non-empty and finite")
        if type(timestamp_ns) is not int or timestamp_ns <= 0:
            raise HandGeometryRejected("One Euro timestamp must be a positive host monotonic timestamp")

        if previous is not None and current.shape != previous.raw.shape:
            raise HandGeometryRejected("One Euro input shape changed without a filter reset")
        if previous is None or timestamp_ns - previous.timestamp_ns > MAX_SAMPLE_GAP_NS:
            state = OneEuroState(
                timestamp_ns=timestamp_ns,
                raw=current.copy(),
                filtered=current.copy(),
                derivative=np.zeros_like(current),
            )
            return current.copy(), state

        if timestamp_ns <= previous.timestamp_ns:
            raise HandGeometryRejected("hand landmark filter timestamp did not advance")

        dt_s = (timestamp_ns - previous.timestamp_ns) * 1e-9
        derivative = (current - previous.raw) / dt_s
        derivative_alpha = self._alpha(self.derivative_cutoff_hz, dt_s)
        filtered_derivative = (
            derivative_alpha * derivative
            + (1.0 - derivative_alpha) * previous.derivative
        )
        cutoff = self.min_cutoff_hz + self.beta * np.abs(filtered_derivative)
        value_alpha = self._alpha(cutoff, dt_s)
        filtered = (
            value_alpha * current
            + (1.0 - value_alpha) * previous.filtered
        )
        if not np.isfinite(filtered).all() or not np.isfinite(filtered_derivative).all():
            raise HandGeometryRejected("One Euro filter produced non-finite output")
        state = OneEuroState(
            timestamp_ns=timestamp_ns,
            raw=current.copy(),
            filtered=filtered.copy(),
            derivative=filtered_derivative.copy(),
        )
        return filtered, state


class HandLandmarkFilter:
    """Filter hand-bone directions and reconstruct calibrated bone lengths.

    The 15 MCP-to-tip segment lengths come from HandCalibration. The five
    wrist-to-MCP lengths are filtered as scalar measurements because the
    existing calibration intentionally does not store those five lengths.
    """

    def __init__(
        self,
        *,
        min_cutoff_hz: float = 1.0,
        beta: float = 0.05,
        derivative_cutoff_hz: float = 1.0,
    ):
        self.direction_filter = OneEuroFilter(
            min_cutoff_hz=min_cutoff_hz,
            beta=beta,
            derivative_cutoff_hz=derivative_cutoff_hz,
        )
        self.base_length_filter = OneEuroFilter(
            min_cutoff_hz=min_cutoff_hz,
            beta=beta,
            derivative_cutoff_hz=derivative_cutoff_hz,
        )
        self.state: HandLandmarkFilterState | None = None

    def reset(self) -> None:
        self.state = None

    def propose(
        self,
        landmarks: np.ndarray,
        calibrated_bone_lengths: np.ndarray,
        *,
        timestamp_ns: int,
        sequence_id: int | None,
    ) -> tuple[np.ndarray, HandLandmarkFilterState]:
        points = np.asarray(landmarks, dtype=np.float64)
        calibrated = np.asarray(calibrated_bone_lengths, dtype=np.float64)
        if points.shape != (21, 3) or not np.isfinite(points).all():
            raise HandGeometryRejected("hand filter requires finite landmarks with shape (21, 3)")
        if calibrated.shape != (5, 3) or not np.isfinite(calibrated).all() or np.any(calibrated <= 0):
            raise HandGeometryRejected("calibrated hand bone lengths must have shape (5, 3) and be positive")

        if type(timestamp_ns) is not int or timestamp_ns <= 0:
            raise HandGeometryRejected("landmarks require a positive host receive timestamp")
        if sequence_id is not None and (type(sequence_id) is not int or sequence_id <= 0):
            raise HandGeometryRejected("landmark packet sequence must be a positive integer")
        previous = self.state
        if previous is not None and sequence_id is not None and sequence_id == previous.sequence_id:
            return previous.landmarks.copy(), previous
        if previous is not None and timestamp_ns <= previous.timestamp_ns:
            raise HandGeometryRejected("new hand landmark sequence has a non-increasing receive timestamp")

        if (previous is not None and previous.sequence_id is not None
                and sequence_id is not None and sequence_id < previous.sequence_id):
            raise HandGeometryRejected("hand landmark sequence moved backwards without reset")
        vectors = points[FINGER_CHAINS] - points[BONE_PARENTS.reshape(5, 4)]
        lengths = np.linalg.norm(vectors, axis=2)
        if not np.isfinite(lengths).all() or np.any(lengths < 0.002) or np.any(lengths > 0.18):
            raise HandGeometryRejected("hand filter received degenerate or implausible bone lengths")
        directions = vectors / lengths[:, :, None]

        filtered_directions, direction_state = self.direction_filter.propose(
            directions,
            timestamp_ns=timestamp_ns,
            previous=None if previous is None else previous.direction_state,
        )
        filtered_base_lengths, base_length_state = self.base_length_filter.propose(
            lengths[:, 0],
            timestamp_ns=timestamp_ns,
            previous=None if previous is None else previous.base_length_state,
        )

        direction_norms = np.linalg.norm(filtered_directions, axis=2, keepdims=True)
        if not np.isfinite(direction_norms).all() or np.any(direction_norms < 1e-6):
            raise HandGeometryRejected("filtered hand-bone direction is degenerate")
        unit_directions = filtered_directions / direction_norms
        if (
            not np.isfinite(filtered_base_lengths).all()
            or np.any(filtered_base_lengths < 0.002)
            or np.any(filtered_base_lengths > 0.18)
        ):
            raise HandGeometryRejected("filtered wrist-to-MCP bone length is implausible")

        reconstructed = np.zeros((21, 3), dtype=np.float64)
        segment_lengths = np.column_stack((filtered_base_lengths, calibrated))
        reconstructed[FINGER_CHAINS] = np.cumsum(unit_directions * segment_lengths[..., None], axis=1)
        # Independent direction updates can tilt the index-to-pinky axis. Restore
        # the same anatomical frame used by the solver, preserving all distances.
        reconstructed = prepare_landmarks(reconstructed)
        state = HandLandmarkFilterState(
            timestamp_ns=int(timestamp_ns),
            sequence_id=None if sequence_id is None else int(sequence_id),
            direction_state=direction_state,
            base_length_state=base_length_state,
            landmarks=reconstructed.copy(),
        )
        return reconstructed, state

    def commit(self, state: HandLandmarkFilterState) -> None:
        self.state = state
