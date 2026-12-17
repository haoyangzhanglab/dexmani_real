"""策略部署的执行参数与默认实验预算。"""

from dataclasses import dataclass
from typing import Literal

from dexmani_real.configs.validation import positive_seconds

DEFAULT_NUM_EPISODES = 20
DEFAULT_MAX_DURATION_S = 60.0


def resolve_budget(num_episodes: int | None, max_duration_s: float | None) -> tuple[int | None, float | None]:
    if num_episodes is not None and (type(num_episodes) is not int or num_episodes < 1):
        raise ValueError("num_episodes must be a positive integer or None")
    if max_duration_s is not None:
        max_duration_s = positive_seconds("max_duration_s", max_duration_s)
    return num_episodes, max_duration_s


@dataclass(frozen=True)
class ExecutionConfig:
    # 未指定时使用 checkpoint 保存的控制周期。
    control_dt_s: float | None = None
    # action_steps 限制每次执行的步数，预测全长决定可提交窗口。
    # None 使用 checkpoint n_action_steps；显式值须在 [1, future_steps] 内。
    action_steps: int | None = None
    mode: Literal["sync", "async", "rtc"] = "sync"
    # Async 必须按实测延迟指定，RTC 省略时提前一步，Sync 不预取。
    prefetch_steps: int | None = None
    # 仅 RTC 使用，默认 10.0。显式设为 0.0 可在相同调度下关闭引导。
    rtc_guidance_cap: float | None = None
    # 回放测量后的暂定来源年龄预算，非真机安全保证。
    hoi_max_age_s: float = 0.25

    @property
    def control_hz(self) -> float:
        """预检、录制和人工接管共用解析后的策略周期。"""
        assert self.control_dt_s is not None
        return 1 / self.control_dt_s
