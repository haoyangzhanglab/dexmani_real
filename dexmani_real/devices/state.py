"""设备实测快照和反馈时效。"""

import time
from dataclasses import dataclass

import numpy as np

from dexmani_real.configs.xarm7 import ArmConfig
from dexmani_real.configs.xhand import HandConfig
from dexmani_real.devices.commands import FeedbackUnavailable
from dexmani_real.utils.timing import sample_is_fresh


@dataclass(frozen=True, slots=True)
class RobotState:
    """来自设备进程的臂手实测快照。保留各自的采样时间，禁用手部时 hand 为 None。"""

    arm: np.ndarray
    hand: np.ndarray | None

    def arm_fresh(self, config: ArmConfig, now_ns: int) -> bool:
        return sample_is_fresh(self.arm["timestamp_ns"][0], config.feedback_max_age_s, now_ns)

    def feedback_issue(self, arm: ArmConfig, hand: HandConfig, *, now_ns: int | None = None) -> str | None:
        """按同一检查时刻核对设备各自的来源时间。长计算后可用新的时刻复核。"""
        now = time.monotonic_ns() if now_ns is None else now_ns
        if not self.arm_fresh(arm, now):
            return "arm_feedback_stale"
        if hand.enabled:
            if self.hand is None:
                return "hand_feedback_unavailable"
            if not sample_is_fresh(self.hand["timestamp_ns"][0], hand.feedback_max_age_s, now):
                return "hand_timestamp_ns_unavailable_or_stale"
            if self.hand["overcurrent"][0]:
                return "hand_overcurrent"
        return None

    def require_feedback(self, arm: ArmConfig, hand: HandConfig, *, stage="device feedback") -> None:
        if issue := self.feedback_issue(arm, hand):
            raise FeedbackUnavailable(f"{stage}: {issue}")

    def sampled_since(self, after_ns: int | None, *, hand_enabled: bool) -> bool:
        return after_ns is None or (
            int(self.arm["timestamp_ns"][0]) >= after_ns
            and (not hand_enabled or (self.hand is not None and int(self.hand["timestamp_ns"][0]) >= after_ns))
        )
