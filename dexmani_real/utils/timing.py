"""绝对时钟调度与来源时效判断。"""

import math

# 首次设备反馈和控制观测的等待预算。
INITIAL_STATE_TIMEOUT_S = 1.0


def same_control_period(first_s: float, second_s: float) -> bool:
    """允许检查点和 Raw 周期的浮点表示差异。"""
    return math.isclose(first_s, second_s, rel_tol=1e-6)


def next_tick_ns(planned_ns: int, period_ns: int, now_ns: int) -> int:
    """跳到时钟网格的下一个未来时刻，不补发已错过的点。"""
    return planned_ns + max(1, (now_ns - planned_ns) // period_ns + 1) * period_ns


def sampling_clock_ns(control_hz: float) -> int:
    """验证采样频率并返回整数纳秒周期。"""
    if not 0 < control_hz < math.inf:
        raise ValueError("control_hz must be finite and positive")
    period_ns = 1e9 / control_hz
    if not math.isfinite(period_ns) or (rounded := round(period_ns)) < 1:
        raise ValueError("control period must round to at least one finite nanosecond")
    return rounded


def sample_is_fresh(timestamp_ns, max_age_s, now_ns):
    stamp = int(timestamp_ns)
    return 0 < stamp <= now_ns and now_ns - stamp < int(max_age_s * 1e9)
