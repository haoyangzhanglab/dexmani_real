"""绝对时钟调度与来源时效判断。"""

from __future__ import annotations

import logging
import math


def next_tick_ns(planned_ns: int, period_ns: int, now_ns: int) -> int:
    """跳到时钟网格的下一个未来时刻，不补发已错过的点。"""
    return planned_ns + max(1, (now_ns - planned_ns) // period_ns + 1) * period_ns


def sampling_clock_ns(control_hz: float) -> int:
    """验证采样频率并返回整数纳秒周期。"""
    if not math.isfinite(control_hz) or control_hz <= 0:
        raise ValueError("control_hz must be finite and positive")
    period_ns = 1e9 / control_hz
    if not math.isfinite(period_ns):
        raise ValueError("control period must be finite")
    dt_ns = round(period_ns)
    if dt_ns <= 0:
        raise ValueError("control period must be at least one nanosecond")
    return dt_ns


def sample_is_fresh(timestamp_ns, max_age_s, now_ns):
    stamp = int(timestamp_ns)
    return 0 < stamp <= now_ns and now_ns - stamp < int(max_age_s * 1e9)


def add_submission_timing(timing, event, **fields):
    """Optional trace storage must preserve the outcome and exception from the device path."""
    try:
        timing.add(event, **fields)
    except Exception:
        logging.getLogger(__name__).exception("Could not capture %s timing", event)
