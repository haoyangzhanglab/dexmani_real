"""策略部署的执行参数与默认实验预算。"""

from dataclasses import dataclass
from typing import Literal

from dexmani_real.config import positive_seconds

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
    # None 在加载 checkpoint 后解析。Async 使用 min(action_steps, future_steps // 2)，RTC 使用一步。
    # 两种预取模式都给下一段至少留出一步执行和一拍交接。
    prefetch_steps: int | None = None
    rtc_guidance_cap: float = 10.0
    # 回放测量后的暂定来源年龄预算，非真机安全保证。
    hoi_max_age_s: float = 0.25
