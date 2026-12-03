"""Read-only diagnostics for paired Quest wrist and hand telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot, isclose
from sys import float_info

import numpy as np

from dexmani_real.teleop.retargeting.landmarks import prepare_landmarks


def validate_wrist_quaternion(value) -> None:
    """Allow the HTS wire format's rounding of four unit components to 3 decimals."""
    quaternion = np.asarray(value)
    if quaternion.shape != (4,) or quaternion.dtype.kind not in "fiu":
        raise ValueError("wrist quaternion must be a real WXYZ 4-vector")
    # The Euclidean norm error from rounding is at most sqrt(4) * 0.0005.
    if not isclose(hypot(*quaternion), 1.0, rel_tol=0, abs_tol=0.001000001):
        raise ValueError("wrist quaternion norm is outside HTS rounding tolerance")


def _positive_uint64(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer")
    value = int(value)
    if not 0 < value < 2**64:
        raise ValueError(f"{name} is outside the positive uint64 range")
    return value


def _percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    p50, p95, p99 = np.percentile(np.asarray(values, dtype=np.float64), [50, 95, 99])
    return {
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(max(values)),
    }


@dataclass
class VRStreamDiagnostics:
    """Summarize host-received HTS frames without changing control or Raw data."""

    max_age_s: float = 0.5
    frames: int = 0
    invalid_frames: int = 0
    stale_frames: int = 0
    wrist_updates: int = 0
    landmark_updates: int = 0
    wrist_sequence_gaps: int = 0
    landmark_sequence_gaps: int = 0
    disconnects: int = 0
    last_error: str | None = None
    _last_wrist_sequence: int | None = None
    _last_landmark_sequence: int | None = None
    _last_wrist_timestamp_ns: int | None = None
    _last_landmark_timestamp_ns: int | None = None
    _last_observed_ns: int = 0
    _stream_start_ns: int = 0
    _wrist_intervals_ms: list[float] = field(default_factory=list)
    _landmark_intervals_ms: list[float] = field(default_factory=list)
    _pair_skew_ms: list[float] = field(default_factory=list)
    _receive_age_ms: list[float] = field(default_factory=list)

    def __post_init__(self):
        if (
            isinstance(self.max_age_s, bool)
            or not isinstance(self.max_age_s, (int, float, np.integer, np.floating))
            or not 0 < self.max_age_s <= float_info.max
        ):
            raise ValueError("max_age_s must be finite and positive")
        self.max_age_s = float(self.max_age_s)

    def reject(self, reason: str) -> None:
        self.invalid_frames += 1
        self.last_error = str(reason)

    def reset_stream(self, *, disconnected_ns: int | None = None) -> None:
        """Forget per-connection sequence history while retaining aggregate metrics."""
        self._stream_start_ns = (
            self._last_observed_ns
            if disconnected_ns is None
            else _positive_uint64(disconnected_ns, "disconnect timestamp")
        )
        self._last_wrist_sequence = None
        self._last_landmark_sequence = None
        self._last_wrist_timestamp_ns = None
        self._last_landmark_timestamp_ns = None

    @staticmethod
    def _component_update(
        sequence: int,
        timestamp_ns: int,
        previous_sequence: int | None,
        previous_timestamp_ns: int | None,
        name: str,
    ) -> tuple[bool, int]:
        if previous_sequence is None or previous_timestamp_ns is None:
            return True, 0
        if sequence < previous_sequence:
            raise ValueError(f"{name} sequence moved backwards")
        if sequence == previous_sequence:
            if timestamp_ns != previous_timestamp_ns:
                raise ValueError(f"{name} timestamp changed without a new sequence")
            return False, 0
        if timestamp_ns < previous_timestamp_ns:
            raise ValueError(f"{name} timestamp moved backwards")
        return True, sequence - previous_sequence - 1

    def observe(
        self,
        *,
        wrist_pos: np.ndarray,
        wrist_quat_wxyz: np.ndarray,
        landmarks: np.ndarray,
        wrist_recv_ts_ns: int,
        landmarks_recv_ts_ns: int,
        wrist_sequence_id: int,
        landmarks_sequence_id: int,
        now_ns: int,
    ) -> bool:
        """Admit one paired frame; malformed frames do not advance counters or clocks."""
        try:
            position = np.asarray(wrist_pos)
            if (
                position.shape != (3,)
                or position.dtype.kind not in "fiu"
                or not np.isfinite(position).all()
            ):
                raise ValueError("wrist position must be a finite 3-vector")
            validate_wrist_quaternion(wrist_quat_wxyz)
            if np.asarray(landmarks).dtype.kind not in "fiu":
                raise ValueError("hand landmarks must be real coordinates")
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                prepare_landmarks(landmarks)
            now_ns = _positive_uint64(now_ns, "diagnostic clock")
            wrist_recv_ts_ns = _positive_uint64(wrist_recv_ts_ns, "wrist timestamp")
            landmarks_recv_ts_ns = _positive_uint64(
                landmarks_recv_ts_ns, "landmarks timestamp"
            )
            wrist_sequence_id = _positive_uint64(wrist_sequence_id, "wrist sequence")
            landmarks_sequence_id = _positive_uint64(
                landmarks_sequence_id, "landmarks sequence"
            )
            if now_ns < self._last_observed_ns:
                raise ValueError("diagnostic clock moved backwards")
            if now_ns < max(wrist_recv_ts_ns, landmarks_recv_ts_ns):
                raise ValueError("receive timestamp is later than the diagnostic clock")
            if min(wrist_recv_ts_ns, landmarks_recv_ts_ns) < self._stream_start_ns:
                raise ValueError("component predates the current connection")
            wrist_new, wrist_gap = self._component_update(
                wrist_sequence_id,
                wrist_recv_ts_ns,
                self._last_wrist_sequence,
                self._last_wrist_timestamp_ns,
                "wrist",
            )
            landmarks_new, landmarks_gap = self._component_update(
                landmarks_sequence_id,
                landmarks_recv_ts_ns,
                self._last_landmark_sequence,
                self._last_landmark_timestamp_ns,
                "landmarks",
            )
        except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
            self.reject(str(exc))
            return False

        if wrist_new:
            if self._last_wrist_timestamp_ns is not None:
                self._wrist_intervals_ms.append(
                    (wrist_recv_ts_ns - self._last_wrist_timestamp_ns) / 1e6
                )
            self.wrist_updates += 1
            self.wrist_sequence_gaps += wrist_gap
            self._last_wrist_sequence = wrist_sequence_id
            self._last_wrist_timestamp_ns = wrist_recv_ts_ns

        if landmarks_new:
            if self._last_landmark_timestamp_ns is not None:
                self._landmark_intervals_ms.append(
                    (landmarks_recv_ts_ns - self._last_landmark_timestamp_ns) / 1e6
                )
            self.landmark_updates += 1
            self.landmark_sequence_gaps += landmarks_gap
            self._last_landmark_sequence = landmarks_sequence_id
            self._last_landmark_timestamp_ns = landmarks_recv_ts_ns

        receive_age_ns = now_ns - min(wrist_recv_ts_ns, landmarks_recv_ts_ns)
        self._receive_age_ms.append(receive_age_ns / 1e6)
        self._pair_skew_ms.append(abs(wrist_recv_ts_ns - landmarks_recv_ts_ns) / 1e6)
        if receive_age_ns / 1e9 >= self.max_age_s:
            self.stale_frames += 1
        self._last_observed_ns = now_ns
        self.frames += 1
        return True

    def summary(self) -> dict[str, object]:
        return {
            "frames": self.frames,
            "invalid_frames": self.invalid_frames,
            "stale_frames": self.stale_frames,
            "wrist_updates": self.wrist_updates,
            "landmark_updates": self.landmark_updates,
            "wrist_sequence_gaps": self.wrist_sequence_gaps,
            "landmark_sequence_gaps": self.landmark_sequence_gaps,
            "disconnects": self.disconnects,
            "wrist_interarrival_ms": _percentiles(self._wrist_intervals_ms),
            "landmark_interarrival_ms": _percentiles(self._landmark_intervals_ms),
            "wrist_landmark_skew_ms": _percentiles(self._pair_skew_ms),
            "receive_age_ms": _percentiles(self._receive_age_ms),
            "last_error": self.last_error,
        }
