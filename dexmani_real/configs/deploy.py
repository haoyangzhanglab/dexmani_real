"""试次预算、轨迹回放及策略执行参数。"""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

from dexmani_real.configs.io import DEFAULTS, read_yaml
from dexmani_real.configs.validation import require_integers, require_nonnegative, require_positive
from dexmani_real.paths import PRESET_DIR
from dexmani_real.utils.validation import positive_number

DEFAULT_TASK_NAME = "test"
# 初始实测到首行之间没有示教轨迹，实验配置不能放宽已有的起动上限。
_REPLAY_START_LIMIT_DEG = 10


@dataclass(frozen=True)
class RunConfig:
    """命令行可覆盖的实验预算和推理环境。"""

    num_episodes: int | None
    max_duration_s: float | None
    seed: int
    device: str

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("run requires an integer seed and nonempty device")
        if self.num_episodes is not None and (type(self.num_episodes) is not int or self.num_episodes < 1):
            raise ValueError("num_episodes must be a positive integer or None")
        if self.max_duration_s is not None:
            positive_number("max_duration_s", self.max_duration_s)


@dataclass(frozen=True)
class ReplayConfig:
    """整段按原始频率执行，仅允许调整起步条件和末行的观察时间。"""

    max_start_error_deg: float
    endpoint_dwell_s: float

    def __post_init__(self) -> None:
        error = positive_number("replay.max_start_error_deg", self.max_start_error_deg)
        if error > _REPLAY_START_LIMIT_DEG:
            raise ValueError(f"replay.max_start_error_deg must not exceed {_REPLAY_START_LIMIT_DEG} degrees")
        positive_number("replay.endpoint_dwell_s", self.endpoint_dwell_s)


DEFAULT_REPLAY = ReplayConfig(**DEFAULTS["replay"])


@dataclass(frozen=True)
class ExecutionConfig:
    # 未指定时使用 checkpoint 保存的控制周期。
    control_dt_s: float | None
    # action_steps 限制每次执行的步数，预测全长决定可提交窗口。
    # None 使用 checkpoint n_action_steps；显式值须在 [1, future_steps] 内。
    action_steps: int | None
    mode: Literal["sync", "async", "rtc"]
    # 最多提前几步预取。Async 必填，RTC 沿用 rtc.yaml，Sync 不预取。
    prefetch_steps: int | None
    # 仅 RTC 使用。显式设为 0.0 可在相同调度下关闭引导。
    rtc_guidance_cap: float | None
    # 从最新一行最早的模型来源到首步确认。后续每完整提交一步只放宽一拍。
    max_prediction_age_s: float
    # 推理在途和自主执行无提交的最长等待，独立于设备租期和模型关闭时间。
    policy_stall_timeout_s: float
    # 回放测量后的暂定来源年龄预算，非真机安全保证。
    hoi_max_age_s: float
    hoi_start_timeout_s: float

    def validate(self) -> None:
        """只检查与权重无关的执行条件。标注和导出可单独使用跟踪有效期。"""
        if self.mode not in ("sync", "async", "rtc"):
            raise ValueError("execution.mode must be sync, async or rtc")
        if self.control_dt_s is not None:
            period = positive_number("execution.control_dt_s", self.control_dt_s) * 1e9
            if not isfinite(period) or period < 1:
                raise ValueError("execution.control_dt_s must be at least one finite nanosecond")
        if self.action_steps is not None:
            require_integers(self, "action_steps", minimum=1)
        if self.mode == "sync" and self.prefetch_steps is not None:
            raise ValueError("sync does not use execution.prefetch_steps")
        if self.mode == "async" or self.prefetch_steps is not None:
            require_integers(self, "prefetch_steps", minimum=1)
        if self.rtc_guidance_cap is not None:
            if self.mode != "rtc":
                raise ValueError("execution.rtc_guidance_cap is only used in rtc mode")
            require_nonnegative(self, "rtc_guidance_cap")
        require_positive(self, "max_prediction_age_s", "policy_stall_timeout_s")
        max_age_ns = self.max_prediction_age_s * 1e9
        stall_ns = self.policy_stall_timeout_s * 1e9
        if not isfinite(stall_ns) or not isfinite(max_age_ns) or round(stall_ns) <= round(max_age_ns):
            raise ValueError("policy_stall_timeout_s must exceed max_prediction_age_s in finite nanoseconds")

    @property
    def control_hz(self) -> float:
        """预检、录制和人工接管共用解析后的策略周期。"""
        assert self.control_dt_s is not None
        return 1 / self.control_dt_s


DEFAULT_EXECUTION = ExecutionConfig(**DEFAULTS["execution"])
RTC_PRESET = replace(DEFAULT_EXECUTION, **read_yaml(PRESET_DIR / "rtc.yaml")["execution"])
