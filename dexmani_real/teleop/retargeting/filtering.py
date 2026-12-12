"""Timestamp-aware One Euro filtering for calibrated Quest hand landmarks."""

from dataclasses import dataclass

import numpy as np

from dexmani_real.config.teleop import HandRetargetingConfig
from dexmani_real.geometry.hand import (
    BONE_PARENTS,
    FINGER_CHAINS,
    HandGeometryRejected,
    prepare_landmarks,
)
from dexmani_real.teleop.retargeting.landmarks import HandCalibration

# Longer gaps between Quest packets start a new filter history.
MAX_SAMPLE_GAP_NS = 500_000_000


@dataclass(frozen=True)
class OneEuroState:
    raw: np.ndarray
    filtered: np.ndarray
    derivative: np.ndarray


@dataclass(frozen=True)
class HandLandmarkFilterState:
    sequence_id: int
    timestamp_ns: int
    direction_state: OneEuroState
    base_length_state: OneEuroState
    landmarks: np.ndarray


def _alpha(cutoff_hz: np.ndarray | float, dt_s: float):
    tau = 1.0 / (2.0 * np.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt_s)


def _one_euro(
    current: np.ndarray, previous: OneEuroState | None, dt_s: float, config: HandRetargetingConfig,
) -> OneEuroState:
    if previous is None:
        return OneEuroState(current, current, np.zeros_like(current))
    derivative = (current - previous.raw) / dt_s
    derivative_alpha = _alpha(config.landmark_filter_derivative_cutoff_hz, dt_s)
    filtered_derivative = derivative_alpha * derivative + (1.0 - derivative_alpha) * previous.derivative
    cutoff = config.landmark_filter_min_cutoff_hz + config.landmark_filter_beta * np.abs(filtered_derivative)
    value_alpha = _alpha(cutoff, dt_s)
    filtered = value_alpha * current + (1.0 - value_alpha) * previous.filtered
    if not np.isfinite(filtered).all() or not np.isfinite(filtered_derivative).all():
        raise HandGeometryRejected("One Euro filter produced non-finite output")
    return OneEuroState(current, filtered, filtered_derivative)


def filter_landmarks(
    landmarks: np.ndarray,
    calibration: HandCalibration,
    config: HandRetargetingConfig,
    previous: HandLandmarkFilterState | None,
    *,
    timestamp_ns: int,
    sequence_id: int,
) -> HandLandmarkFilterState:
    """从掌系关键点和上次提交的状态计算候选，是否提交由重定向器决定。

    五段腕到掌指关节的长度参与滤波，另外十五段指骨使用标定长度。
    """
    if type(timestamp_ns) is not int or timestamp_ns <= 0:
        raise HandGeometryRejected("landmarks require a positive host receive timestamp")
    if type(sequence_id) is not int or sequence_id <= 0:
        raise HandGeometryRejected("landmark packet sequence must be a positive integer")
    dt_s = 0.0
    if previous is not None:
        if sequence_id == previous.sequence_id:
            if timestamp_ns != previous.timestamp_ns:
                raise HandGeometryRejected("repeated landmark sequence has a different receive timestamp")
            return previous
        if sequence_id < previous.sequence_id:
            raise HandGeometryRejected("hand landmark sequence moved backwards without reset")
        elapsed_ns = timestamp_ns - previous.timestamp_ns
        if elapsed_ns <= 0:
            raise HandGeometryRejected("hand landmark filter timestamp did not advance")
        if elapsed_ns > MAX_SAMPLE_GAP_NS:
            previous = None
        else:
            dt_s = elapsed_ns * 1e-9
    vectors = landmarks[FINGER_CHAINS] - landmarks[BONE_PARENTS.reshape(5, 4)]
    lengths = np.linalg.norm(vectors, axis=2)
    if not np.isfinite(lengths).all() or np.any(lengths < 0.002) or np.any(lengths > 0.18):
        raise HandGeometryRejected("hand filter received degenerate or implausible bone lengths")
    directions = vectors / lengths[:, :, None]

    direction_state = _one_euro(directions, previous.direction_state if previous else None, dt_s, config)
    base_length_state = _one_euro(lengths[:, 0], previous.base_length_state if previous else None, dt_s, config)

    filtered_directions = direction_state.filtered
    direction_norms = np.linalg.norm(filtered_directions, axis=2, keepdims=True)
    if not np.isfinite(direction_norms).all() or np.any(direction_norms < 1e-6):
        raise HandGeometryRejected("filtered hand-bone direction is degenerate")
    unit_directions = filtered_directions / direction_norms
    reconstructed = np.zeros((21, 3), dtype=np.float64)
    segment_lengths = np.column_stack((base_length_state.filtered, calibration.bone_lengths))
    reconstructed[FINGER_CHAINS] = np.cumsum(unit_directions * segment_lengths[..., None], axis=1)
    # Independent direction updates can tilt the index-to-pinky axis. Restore
    # the same anatomical frame used by the solver, preserving all distances.
    return HandLandmarkFilterState(
        sequence_id, timestamp_ns, direction_state, base_length_state, prepare_landmarks(reconstructed)
    )
