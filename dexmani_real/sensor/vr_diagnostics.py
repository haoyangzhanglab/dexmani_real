"""Read-only diagnostics for paired HTS wrist and landmark samples."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot, isclose
from sys import float_info

import numpy as np

from dexmani_real.geometry.hand import prepare_landmarks
from dexmani_real.sensor.vr import VRSample
from dexmani_real.utils.timing import sample_is_fresh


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
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99), "max": max(values)}


@dataclass
class _ComponentStats:
    previous: tuple[int, int] | None = None
    updates: int = 0
    gaps: int = 0
    intervals_ms: list[float] = field(default_factory=list)

    def check(self, sequence: int, stamp: int, name: str) -> tuple[int, int]:
        sequence = _positive_uint64(sequence, f"{name} sequence")
        stamp = _positive_uint64(stamp, f"{name} timestamp")
        if self.previous is not None:
            last_sequence, last_stamp = self.previous
            if sequence < last_sequence or stamp < last_stamp:
                raise ValueError(f"{name} sequence or timestamp moved backwards")
            if sequence == last_sequence and stamp != last_stamp:
                raise ValueError(f"{name} timestamp changed without a new sequence")
        return sequence, stamp

    def record(self, current: tuple[int, int]) -> None:
        if current == self.previous:
            return
        if self.previous is not None:
            last_sequence, last_stamp = self.previous
            sequence, stamp = current
            self.gaps += sequence - last_sequence - 1
            self.intervals_ms.append((stamp - last_stamp) / 1e6)
        self.previous = current
        self.updates += 1


class VRStreamDiagnostics:
    def __init__(self, max_age_s: float = 0.5):
        if (
            isinstance(max_age_s, bool)
            or not isinstance(max_age_s, (int, float, np.integer, np.floating))
            or not 0 < max_age_s <= float_info.max / 1e9
        ):
            raise ValueError("max_age_s must be positive and finite in nanoseconds")
        self.max_age_s = float(max_age_s)
        self.invalid_frames = self.stale_frames = self.disconnects = 0
        self.last_error: str | None = None
        self._wrist = _ComponentStats()
        self._landmarks = _ComponentStats()
        self._last_observed_ns = self._stream_start_ns = 0
        self._skew_ms: list[float] = []
        self._age_ms: list[float] = []

    @property
    def frames(self) -> int:
        return len(self._age_ms)

    def record_disconnect(self, now_ns: int) -> None:
        self._stream_start_ns = _positive_uint64(now_ns, "disconnect timestamp")
        self._wrist.previous = self._landmarks.previous = None
        self.disconnects += 1

    def observe(self, sample: VRSample, now_ns: int) -> bool:
        """Check both components before committing either one's receive history."""
        try:
            # Four components rounded to 3 decimals can change the norm by up to 0.001.
            pose = sample.pose
            quaternion = np.asarray((pose.qw, pose.qx, pose.qy, pose.qz))
            if quaternion.dtype.kind not in "fiu" or not isclose(
                hypot(*quaternion), 1, rel_tol=0, abs_tol=0.001000001
            ):
                raise ValueError(
                    "wrist quaternion norm is outside HTS rounding tolerance"
                )
            _, _, points = sample.to_flu()
            if points is None:
                raise ValueError("expected a paired right-hand frame")
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                prepare_landmarks(points)

            wrist = self._wrist.check(
                sample.wrist_sequence_id, sample.pose_recv_ts_ns, "wrist"
            )
            hand = self._landmarks.check(
                sample.landmarks_sequence_id, sample.landmarks_recv_ts_ns, "landmarks"
            )
            now_ns = _positive_uint64(now_ns, "diagnostic clock")
            if now_ns < self._last_observed_ns:
                raise ValueError("diagnostic clock moved backwards")
            if max(wrist[1], hand[1]) > now_ns:
                raise ValueError("receive timestamp is later than the diagnostic clock")
            recv_ns = int(sample.recv_ts_ns)
            if recv_ns < self._stream_start_ns:
                raise ValueError("component predates the current connection")
        except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
            self.invalid_frames += 1
            self.last_error = str(exc)
            return False

        self._wrist.record(wrist)
        self._landmarks.record(hand)
        self._age_ms.append((now_ns - recv_ns) / 1e6)
        self._skew_ms.append(abs(wrist[1] - hand[1]) / 1e6)
        if not sample_is_fresh(recv_ns, self.max_age_s, now_ns):
            self.stale_frames += 1
        self._last_observed_ns = now_ns
        return True

    def summary(self) -> dict[str, object]:
        return {
            "frames": self.frames,
            "invalid_frames": self.invalid_frames,
            "stale_frames": self.stale_frames,
            "wrist_updates": self._wrist.updates,
            "landmark_updates": self._landmarks.updates,
            "wrist_sequence_gaps": self._wrist.gaps,
            "landmark_sequence_gaps": self._landmarks.gaps,
            "disconnects": self.disconnects,
            "wrist_interarrival_ms": _percentiles(self._wrist.intervals_ms),
            "landmark_interarrival_ms": _percentiles(self._landmarks.intervals_ms),
            "wrist_landmark_skew_ms": _percentiles(self._skew_ms),
            "receive_age_ms": _percentiles(self._age_ms),
            "last_error": self.last_error,
        }
