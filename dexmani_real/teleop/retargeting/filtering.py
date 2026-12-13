"""Timestamp-aware One Euro filtering for calibrated Quest hand landmarks."""

from dataclasses import dataclass, replace

import numpy as np

from dexmani_real.config.teleop import HandRetargetingConfig
from dexmani_real.geometry.hand import (
    FINGER_CHAINS,
    HandGeometryRejected,
    PalmLandmarks,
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
    palm: PalmLandmarks
    before_batch: "HandLandmarkFilterState | None" = None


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
    palm: PalmLandmarks,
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
        if timestamp_ns < previous.timestamp_ns:
            raise HandGeometryRejected("hand landmark filter timestamp moved backwards")
        if timestamp_ns == previous.timestamp_ns:
            # 同批较新的包替换本批输入，从上一接收时刻重算，不重复推进滤波。
            previous = previous.before_batch
    if previous is not None:
        elapsed_ns = timestamp_ns - previous.timestamp_ns
        if elapsed_ns > MAX_SAMPLE_GAP_NS:
            previous = None
        else:
            dt_s = elapsed_ns * 1e-9
    direction_state = _one_euro(palm.directions, previous.direction_state if previous else None, dt_s, config)
    base_length_state = _one_euro(palm.lengths[:, 0], previous.base_length_state if previous else None, dt_s, config)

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
        sequence_id, timestamp_ns, direction_state, base_length_state, PalmLandmarks(reconstructed),
        replace(previous, before_batch=None) if previous is not None else None,
    )
