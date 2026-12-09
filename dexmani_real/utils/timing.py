"""绝对时钟调度与来源时效判断。"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from contextlib import contextmanager

import numpy as np

# 首次设备反馈和控制观测的等待预算。
INITIAL_STATE_TIMEOUT_S = 1.0


def percentiles_ms(durations_ns: Sequence[int]) -> dict[str, float | None]:
    if not durations_ns:
        return dict.fromkeys(("p50", "p95", "p99", "max"))
    values = np.asarray(durations_ns, dtype=np.float64) / 1e6
    p50, p95, p99 = np.percentile(values, (50, 95, 99))
    return {
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(values.max()),
    }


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


@contextmanager
def optional_diagnostic(stage, *, on_secondary_interrupt=None):
    """记录诊断故障；已有设备错误时锁存诊断中断并保留原错。"""
    try:
        yield
    except KeyboardInterrupt:
        if on_secondary_interrupt is None:
            raise
        on_secondary_interrupt()
        logging.getLogger(__name__).exception("Interrupted while recording %s", stage)
    except Exception:
        logging.getLogger(__name__).exception("Could not record %s", stage)


def record_optional_timing(timing, event, *, on_secondary_interrupt=None, **fields):
    with optional_diagnostic(event, on_secondary_interrupt=on_secondary_interrupt):
        timing.add(event, **fields)
