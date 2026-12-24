"""设备实测快照和反馈时效。"""

import time
from dataclasses import dataclass

import numpy as np

from dexmani_real.configs.devices.xarm7 import XArm7Config
from dexmani_real.configs.devices.xhand import XHandConfig
from dexmani_real.robots.commands import FeedbackUnavailable
from dexmani_real.utils.timing import sample_is_fresh


@dataclass(frozen=True, slots=True)
class RobotState:
    """来自设备进程的臂手实测快照。保留各自的采样时间，禁用手部时 hand 为 None。"""

    arm: np.ndarray
    hand: np.ndarray | None

    def arm_fresh(self, config: XArm7Config, now_ns: int) -> bool:
        return sample_is_fresh(self.arm["timestamp_ns"][0], config.feedback_max_age_s, now_ns)

    def feedback_issue(self, arm: XArm7Config, hand: XHandConfig, *, now_ns: int | None = None) -> str | None:
        """按同一时刻核对来源时间。过流由设备进程按操作处置，不改变实测帧的时效。"""
        now = time.monotonic_ns() if now_ns is None else now_ns
        if not self.arm_fresh(arm, now):
            return "arm_feedback_stale"
        if hand.enabled:
            if self.hand is None:
                return "hand_feedback_unavailable"
            if not sample_is_fresh(self.hand["timestamp_ns"][0], hand.feedback_max_age_s, now):
                return "hand_timestamp_ns_unavailable_or_stale"
        return None

    def require_feedback(self, arm: XArm7Config, hand: XHandConfig, *, stage="device feedback") -> None:
        if issue := self.feedback_issue(arm, hand):
            raise FeedbackUnavailable(f"{stage}: {issue}")

    def sampled_since(self, after_ns: int | None, *, hand_enabled: bool) -> bool:
        return after_ns is None or (
            int(self.arm["timestamp_ns"][0]) >= after_ns
            and (not hand_enabled or (self.hand is not None and int(self.hand["timestamp_ns"][0]) >= after_ns))
        )
