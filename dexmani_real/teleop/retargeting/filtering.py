"""同一接收时刻的手部关键点只推进一次 One Euro 滤波。"""

from dataclasses import dataclass

import numpy as np

from dexmani_real.config.teleop import HandRetargetingConfig
from dexmani_real.geometry.hand import (
    FINGER_CHAINS,
    HandGeometryRejected,
    PalmLandmarks,
)
from dexmani_real.teleop.retargeting.landmarks import HandCalibration

MAX_SAMPLE_GAP_NS = 500_000_000


@dataclass(frozen=True)
class OneEuroState:
    timestamp_ns: int
    raw: np.ndarray
    filtered: np.ndarray
    derivative: np.ndarray


@dataclass(frozen=True)
class HandLandmarkFilterState:
    sequence_id: int
    palm: PalmLandmarks
    current: OneEuroState
    before_batch: OneEuroState | None


def _alpha(cutoff_hz: np.ndarray | float, dt_s: float):
    tau = 1.0 / (2.0 * np.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt_s)


def _one_euro(raw: np.ndarray, timestamp_ns: int, previous: OneEuroState | None, config) -> OneEuroState:
    if previous is None:
        return OneEuroState(timestamp_ns, raw, raw, np.zeros_like(raw))
    dt_s = (timestamp_ns - previous.timestamp_ns) * 1e-9
    velocity = (raw - previous.raw) / dt_s
    alpha = _alpha(config.landmark_filter_derivative_cutoff_hz, dt_s)
    derivative = alpha * velocity + (1.0 - alpha) * previous.derivative
    cutoff = config.landmark_filter_min_cutoff_hz + config.landmark_filter_beta * np.abs(derivative)
    alpha = _alpha(cutoff, dt_s)
    filtered = alpha * raw + (1.0 - alpha) * previous.filtered
    if not np.isfinite(filtered).all() or not np.isfinite(derivative).all():
        raise HandGeometryRejected("One Euro filter produced non-finite output")
    return OneEuroState(timestamp_ns, raw, filtered, derivative)


def filter_landmarks(
    palm: PalmLandmarks,
    calibration: HandCalibration,
    config: HandRetargetingConfig,
    previous: HandLandmarkFilterState | None,
    *,
    timestamp_ns: int,
    sequence_id: int,
) -> HandLandmarkFilterState:
    """计算候选状态，提交由重定向器决定。同批较新的包从上批末尾重算。"""
    if type(timestamp_ns) is not int or timestamp_ns <= 0:
        raise HandGeometryRejected("landmarks require a positive host receive timestamp")
    if type(sequence_id) is not int or sequence_id <= 0:
        raise HandGeometryRejected("landmark packet sequence must be a positive integer")
    baseline = None
    if previous is not None:
        elapsed = timestamp_ns - previous.current.timestamp_ns
        if sequence_id == previous.sequence_id:
            if elapsed:
                raise HandGeometryRejected("repeated landmark sequence has a different receive timestamp")
            return previous
        if sequence_id < previous.sequence_id:
            raise HandGeometryRejected("hand landmark sequence moved backwards without reset")
        if elapsed < 0:
            raise HandGeometryRejected("hand landmark filter timestamp moved backwards")
        if elapsed <= MAX_SAMPLE_GAP_NS:
            baseline = previous.current if elapsed else previous.before_batch

    # 每指一行，首列为腕到指根的距离，随后是四段骨骼的方向。各分量独立滤波。
    raw = np.column_stack((palm.lengths[:, 0], palm.directions.reshape(len(FINGER_CHAINS), -1)))
    current = _one_euro(raw, timestamp_ns, baseline, config)
    directions = current.filtered[:, 1:].reshape(palm.directions.shape)
    norms = np.linalg.norm(directions, axis=2, keepdims=True)
    if np.any(norms < 1e-6):
        raise HandGeometryRejected("filtered hand-bone direction is degenerate")
    lengths = np.column_stack((current.filtered[:, 0], calibration.bone_lengths))
    points = np.zeros_like(palm.points)
    points[FINGER_CHAINS] = np.cumsum((directions / norms) * lengths[..., None], axis=1)
    reconstructed = PalmLandmarks(points)
    # 三段指骨已直接使用标定长度。只有掌宽可能因各指方向独立变化而偏离标定值。
    if abs(reconstructed.palm_width / calibration.palm_width - 1) > config.bone_length_tolerance:
        raise HandGeometryRejected("hand bone lengths changed beyond the calibrated tolerance")
    return HandLandmarkFilterState(sequence_id, reconstructed, current, baseline)
