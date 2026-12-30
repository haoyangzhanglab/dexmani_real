import numpy as np
from dexmani_real.configs.real import XArm7Config, XHandConfig
from dexmani_real.robots.errors import FeedbackUnavailable
from dexmani_real.utils import reject_if, sample_is_fresh

STANDSTILL_DWELL_S = 0.30
HOME_POSITION_TOLERANCE_RAD = 0.02

def within_standstill_speed(cfg: XArm7Config, qvel: np.ndarray) -> bool:
    return bool(np.max(np.abs(qvel)) <= cfg.standstill_velocity_tolerance_rad_s)

class ArmStandstillTracker:
    def __init__(self, config: XArm7Config, *, target: np.ndarray | None = None):
        self.config, self.target = config, target
        self.reset()

    def reset(self) -> None:
        self._previous_ns: int | None = None
        self._stable: tuple[np.ndarray, int] | None = None

    def stable_since(self, timestamp_ns: int) -> bool:
        return self._stable is not None and self._stable[1] <= timestamp_ns

    def observe(self, sample: np.void, *, observed_ns: int, require_continuous: bool = False) -> bool:
        sample_ns, previous_ns = int(sample["timestamp_ns"]), self._previous_ns
        qpos, qvel = sample["qpos"], sample["qvel"]

        if previous_ns is not None and not sample_is_fresh(
            previous_ns, self.config.feedback_max_age_s, observed_ns,
        ):
            # 断流后不能沿用先前的停稳时长。
            self._stable = None
            reject_if(
                require_continuous,
                "arm feedback gap exceeded freshness budget",
                FeedbackUnavailable,
            )
        self._previous_ns = sample_ns

        at_target = self.target is None or np.max(np.abs(qpos - self.target)) <= HOME_POSITION_TOLERANCE_RAD
        if not at_target or not within_standstill_speed(self.config, qvel):
            self._stable = None
            return False

        if (
            self._stable is None
            or np.max(np.abs(qpos - self._stable[0])) > self.config.standstill_position_tolerance_rad
        ):
            self._stable = qpos.copy(), observed_ns
        return sample_ns - self._stable[1] >= int(STANDSTILL_DWELL_S * 1e9)

HAND_HOLD_TOLERANCE_RAD, HAND_STABLE_SAMPLES = 0.02, 3
HAND_STANDSTILL_DWELL_NS = 300_000_000

class HandStandstillTracker:
    def __init__(self, config: XHandConfig, after_ns: int):
        self.after_ns, self.max_age_s = after_ns, config.feedback_max_age_s
        self._last_ns = self._ready_ns = 0
        self.reset()

    def reset(self) -> None:
        self.anchor: np.ndarray | None = None
        self.samples = 0

    def observe(self, sample: np.void, *, observed_ns: int, dwell_from_receipt: bool = False) -> bool:
        sample_ns, previous_ns = int(sample["timestamp_ns"]), self._last_ns
        qpos = sample["qpos"]

        fresh = sample_ns >= previous_ns and sample_is_fresh(sample_ns, self.max_age_s, observed_ns)
        self._last_ns = sample_ns if fresh else previous_ns
        if not fresh or sample_ns <= self.after_ns or not np.isfinite(qpos).all():
            self.reset()
            return False

        if sample_ns > previous_ns:
            continuous = sample_is_fresh(previous_ns, self.max_age_s, sample_ns)
            if (
                not continuous
                or self.anchor is None
                or np.max(np.abs(qpos - self.anchor)) > HAND_HOLD_TOLERANCE_RAD
            ):
                self.anchor = qpos.copy()
                self._ready_ns = (observed_ns if dwell_from_receipt else sample_ns) + HAND_STANDSTILL_DWELL_NS
                self.samples = 0
            self.samples += 1
        return self.samples >= HAND_STABLE_SAMPLES and sample_ns >= self._ready_ns
