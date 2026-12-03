"""Read-only diagnostics for paired Quest wrist and hand telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dexmani_real.geometry.pose import normalize_quat_wxyz
from dexmani_real.teleop.retargeting.landmarks import (
    HandGeometryRejected,
    prepare_landmarks,
)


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
    _wrist_intervals_ms: list[float] = field(default_factory=list)
    _landmark_intervals_ms: list[float] = field(default_factory=list)
    _pair_skew_ms: list[float] = field(default_factory=list)
    _receive_age_ms: list[float] = field(default_factory=list)

    def __post_init__(self):
        if (
            isinstance(self.max_age_s, bool)
            or not isinstance(self.max_age_s, (int, float))
            or not np.isfinite(self.max_age_s)
            or self.max_age_s <= 0
        ):
            raise ValueError("max_age_s must be finite and positive")

    def reject(self, reason: str) -> None:
        self.invalid_frames += 1
        self.last_error = str(reason)

    def reset_stream(self) -> None:
        """Forget per-connection sequence history while retaining aggregate metrics."""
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
        if type(sequence) is not int or sequence <= 0:
            raise ValueError(f"{name} sequence must be a positive integer")
        if type(timestamp_ns) is not int or timestamp_ns <= 0:
            raise ValueError(f"{name} receive timestamp must be a positive integer")
        if previous_sequence is None:
            return True, 0
        if sequence < previous_sequence:
            raise ValueError(f"{name} sequence moved backwards")
        if sequence == previous_sequence:
            if timestamp_ns != previous_timestamp_ns:
                raise ValueError(f"{name} timestamp changed without a new sequence")
            return False, 0
        if timestamp_ns < previous_timestamp_ns:
            raise ValueError(f"{name} timestamp moved backwards")
        return True, max(0, sequence - previous_sequence - 1)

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
            position = np.asarray(wrist_pos, dtype=np.float64)
            quaternion = np.asarray(wrist_quat_wxyz, dtype=np.float64)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("wrist position must be a finite 3-vector")
            if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
                raise ValueError("wrist quaternion must be a finite 4-vector")
            normalize_quat_wxyz(quaternion)
            points = prepare_landmarks(landmarks)
            if not np.isfinite(points).all():
                raise ValueError("prepared hand landmarks are non-finite")
            if type(now_ns) is not int or now_ns <= 0:
                raise ValueError("diagnostic clock must be a positive monotonic timestamp")
            if type(wrist_recv_ts_ns) is not int or type(landmarks_recv_ts_ns) is not int:
                raise ValueError("receive timestamps must be integers")
            if now_ns < min(wrist_recv_ts_ns, landmarks_recv_ts_ns):
                raise ValueError("receive timestamp is later than the diagnostic clock")
            wrist_new, wrist_gap = self._component_update(
                wrist_sequence_id, wrist_recv_ts_ns, self._last_wrist_sequence,
                self._last_wrist_timestamp_ns, "wrist",
            )
            landmarks_new, landmarks_gap = self._component_update(
                landmarks_sequence_id, landmarks_recv_ts_ns, self._last_landmark_sequence,
                self._last_landmark_timestamp_ns, "landmarks",
            )
        except (TypeError, ValueError, HandGeometryRejected) as exc:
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

        receive_age_ms = (now_ns - min(wrist_recv_ts_ns, landmarks_recv_ts_ns)) / 1e6
        self._receive_age_ms.append(receive_age_ms)
        self._pair_skew_ms.append(abs(wrist_recv_ts_ns - landmarks_recv_ts_ns) / 1e6)
        if receive_age_ms > self.max_age_s * 1000:
            self.stale_frames += 1
        self.frames += 1
        self.last_error = None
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
