"""策略部署的执行参数与默认实验预算。"""

from dataclasses import dataclass
from numbers import Real
from typing import Literal

from dexmani_real.utils.validation import positive_number

DEFAULT_NUM_EPISODES = 20
DEFAULT_MAX_DURATION_S = 60.0


def resolve_budget(num_episodes: int | None, max_duration_s: float | None) -> tuple[int | None, float | None]:
    if num_episodes is not None and (type(num_episodes) is not int or num_episodes < 1):
        raise ValueError("num_episodes must be a positive integer or None")
    if max_duration_s is not None:
        max_duration_s = positive_number("max_duration_s", max_duration_s)
    return num_episodes, max_duration_s


@dataclass(frozen=True)
class ExecutionConfig:
    # 未指定时使用 checkpoint 保存的控制周期。
    control_dt_s: float | None = None
    # action_steps 限制每次执行的步数，预测全长决定可提交窗口。
    # None 使用 checkpoint n_action_steps；显式值须在 [1, future_steps] 内。
    action_steps: int | None = None
    mode: Literal["sync", "async", "rtc"] = "sync"
    # 最多提前几步预取。Async 必填，RTC 默认一步，Sync 不预取。
    prefetch_steps: int | None = None
    # 仅 RTC 使用，默认 10.0。显式设为 0.0 可在相同调度下关闭引导。
    rtc_guidance_cap: float | None = None
    # 从最新一行最早的模型来源到首步确认。后续每完整提交一步只放宽一拍。
    max_prediction_age_s: float = 0.25
    # 推理在途和自主执行无提交的最长等待，独立于设备租期和模型关闭时间。
    policy_stall_timeout_s: float = 1.0
    # 回放测量后的暂定来源年龄预算，非真机安全保证。
    hoi_max_age_s: float = 0.25

    def __post_init__(self) -> None:
        # 声明值和预检后的生效值都会归档。连续量统一为 Python float，按模式校验仍留在预检。
        for name in (
            "control_dt_s",
            "rtc_guidance_cap",
            "max_prediction_age_s",
            "policy_stall_timeout_s",
            "hoi_max_age_s",
        ):
            value = getattr(self, name)
            if isinstance(value, Real) and not isinstance(value, bool):
                object.__setattr__(self, name, float(value))

    @property
    def control_hz(self) -> float:
        """预检、录制和人工接管共用解析后的策略周期。"""
        assert self.control_dt_s is not None
        return 1 / self.control_dt_s
