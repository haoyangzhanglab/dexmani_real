"""绝对时钟调度与来源时效判断。"""

import math
from math import inf
from numbers import Real


def positive_number(name: str, value: float | None) -> float:
    """实验参数允许实数，避免将 True 当作 1。"""
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < inf:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


# 等待键盘、推理或写盘时，控制线程仍需定期检查反馈与取消。
SERVICE_POLL_S = 0.005

# 首次设备反馈和控制观测的等待预算。
INITIAL_STATE_TIMEOUT_S = 1.0


def same_control_period(first_s: float, second_s: float) -> bool:
    return math.isclose(first_s, second_s, rel_tol=1e-6)


def max_continuous_interval_ns(period_ns: int) -> float:
    return 1.5 * period_ns


def tick_gap(planned_delta, control_delta, period_ns):
    return (planned_delta != period_ns) | (control_delta > max_continuous_interval_ns(period_ns))


def next_tick_ns(planned_ns: int, period_ns: int, now_ns: int) -> int:
    """跳到时钟网格的下一个未来时刻，不补发已错过的点。"""
    return planned_ns + max(1, (now_ns - planned_ns) // period_ns + 1) * period_ns


def sampling_period_ns(hz: float, *, name: str = "control_hz") -> int:
    period_ns = 1e9 / positive_number(name, hz)
    if not math.isfinite(period_ns) or (rounded := round(period_ns)) < 1:
        raise ValueError(f"{name}: period must round to at least one finite nanosecond")
    return rounded


def control_period_ns(
    control_hz: float, hand_budget_ns: int = 0, *, servo_hz: float | None = None, lifetime_ns: int | None = None
) -> int:
    """按控制拍截止的联合命令，必须留出发布和手部写入的时间。"""
    period_ns = sampling_period_ns(control_hz)
    if period_ns <= hand_budget_ns:
        raise ValueError("hand submission budget must fit strictly inside one control period")
    if hand_budget_ns and servo_hz is not None and sampling_period_ns(servo_hz, name="arm.servo_hz") > period_ns:
        raise ValueError("arm.servo_hz must support the joint control frequency")
    if lifetime_ns is not None and lifetime_ns <= period_ns + hand_budget_ns:
        raise ValueError("target lifetime must exceed the control period plus submission budget")
    return period_ns


def sample_is_fresh(timestamp_ns, max_age_s, now_ns):
    stamp = int(timestamp_ns)
    return 0 < stamp <= now_ns and now_ns - stamp < int(max_age_s * 1e9)
