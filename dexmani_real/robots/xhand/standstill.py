"""从不同 XHand 位置查询相对固定姿态的位移确认停稳。"""

import numpy as np

from dexmani_real.configs.devices.xhand import XHandConfig
from dexmani_real.utils.timing import sample_is_fresh

HAND_HOLD_TOLERANCE_RAD = 0.02
HAND_STABLE_SAMPLES = 3
HAND_STANDSTILL_DWELL_NS = 300_000_000


class HandStandstillTracker:
    def __init__(self, config: XHandConfig):
        self.max_age_s = config.feedback_max_age_s
        self._last_ns = 0
        self._anchor_ns = 0
        self._ready_ns = 0
        self.reset()

    def reset(self) -> None:
        self.confirmed_ns = 0
        self.anchor: np.ndarray | None = None
        self.samples = 0

    def observe(self, sample: np.void, *, after_ns: int, observed_ns: int, dwell_from_receipt: bool = False) -> bool:
        """默认按查询起点计时。HOME 从观察到首个合格样本后计时，排除首帧查询耗时。"""
        stamp = int(sample["timestamp_ns"])
        previous = self._last_ns
        if stamp < previous or not sample_is_fresh(stamp, self.max_age_s, observed_ns):
            self.reset()
            return False
        self._last_ns = stamp
        q = sample["qpos"]
        if stamp <= after_ns or not np.isfinite(q).all():
            self.reset()
            return False
        if self._anchor_ns <= after_ns:
            self.reset()
        if stamp > previous:
            if (
                self.anchor is None
                or not sample_is_fresh(previous, self.max_age_s, stamp)
                or np.max(np.abs(q - self.anchor)) > HAND_HOLD_TOLERANCE_RAD
            ):
                self.anchor = q.copy()
                self._anchor_ns = stamp
                self._ready_ns = (observed_ns if dwell_from_receipt else stamp) + HAND_STANDSTILL_DWELL_NS
                self.samples = 0
            self.samples += 1
        stable = self.samples >= HAND_STABLE_SAMPLES and stamp >= self._ready_ns
        self.confirmed_ns = (self.confirmed_ns or observed_ns) if stable else 0
        return stable
