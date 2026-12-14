"""从连续的实测关节反馈判定机械臂停稳。"""

import numpy as np

from dexmani_real.config.xarm7 import ArmConfig
from dexmani_real.robot.commands import FeedbackUnavailable
from dexmani_real.robot.xarm7.protocol import (
    HOME_POSITION_TOLERANCE_RAD,
    STANDSTILL_DWELL_S,
)
from dexmani_real.utils.timing import sample_is_fresh


class ArmStandstillTracker:
    def __init__(self, config: ArmConfig, *, target: np.ndarray | None = None):
        self.config = config
        self.target = target
        self.reset()

    def reset(self) -> None:
        self._previous_ns: int | None = None
        self._stable: tuple[np.ndarray, int] | None = None

    def stable_since(self, timestamp_ns: int) -> bool:
        """当前连续稳定区间是否覆盖指定时刻。"""
        return self._stable is not None and self._stable[1] <= timestamp_ns

    def observe(self, arm_state: np.ndarray, *, observed_ns: int, require_continuous: bool = False) -> bool:
        """调用方已验证本帧新鲜度。首帧查询耗时和重复读取缓存的时间均不计入停稳。"""
        sample_ns = int(arm_state["timestamp_ns"][0])
        q, v = arm_state["qpos"][0], arm_state["qvel"][0]
        previous = self._previous_ns
        if previous is not None and not sample_is_fresh(previous, self.config.feedback_max_age_s, observed_ns):
            # 准备、回位和停机要求连续反馈。人工交接可从当前样本重新累计。
            self._stable = None
            if require_continuous:
                raise FeedbackUnavailable("arm feedback gap exceeded freshness budget")
        self._previous_ns = sample_ns
        valid = np.max(np.abs(v)) <= self.config.standstill_velocity_tolerance_rad_s
        if self.target is not None:
            valid = valid and np.max(np.abs(q - self.target)) <= HOME_POSITION_TOLERANCE_RAD
        if not valid:
            self._stable = None
            return False
        if self._stable is None or np.max(np.abs(q - self._stable[0])) > self.config.standstill_position_tolerance_rad:
            self._stable = q.copy(), observed_ns
        return sample_ns - self._stable[1] >= int(STANDSTILL_DWELL_S * 1e9)
