import logging
import math
import sys
from datetime import datetime, timezone
from numbers import Real
from typing import TypeVar
import numpy as np

logger = logging.getLogger("dexmani_real")

def fields(names, dtype):
    return [(name, dtype) for name in names.split()]

T = TypeVar("T")

def require_value(value: T | None, message: str, error=ValueError) -> T:
    if value is None:
        raise error(message)
    return value

def require(valid, message, error=ValueError):
    if not valid:
        raise error(message)

def reject_if(invalid, message, error=ValueError):
    if invalid:
        raise error(message)

def configure_logging():
    fmt = "[%(asctime)s] %(levelname)s %(module)s: %(message)s"
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=fmt, datefmt="%H:%M:%S")

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def error_detail(stage: str, error: BaseException) -> dict[str, str]:
    return {"stage": stage, "exception_type": type(error).__name__, "message": str(error)}

def raise_cleanup_errors(resource: str, errors: list[tuple[str, BaseException]]) -> None:
    if not errors:
        return
    primary = errors[0][1]
    for stage, error in errors[1:]:
        if error is not primary:
            logger.error("%s %s also failed", resource, stage, exc_info=error)
    raise primary

def positive_number(name: str, value: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < math.inf:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)

# 等待键盘、推理或写盘时，控制线程仍需定期检查反馈与取消。
SERVICE_POLL_S = 0.005
INITIAL_STATE_TIMEOUT_S = 1.0
CONTINUITY_FACTOR = 1.5

def tick_gap(planned_delta, control_delta, period_ns):
    return (planned_delta != period_ns) | (control_delta > CONTINUITY_FACTOR * period_ns)

def next_tick_ns(planned_ns: int, period_ns: int, now_ns: int) -> int:
    # 调用时本拍已到期，跳过错过的周期以免压缩指令间隔。
    periods = (now_ns - planned_ns) // period_ns + 1
    return planned_ns + periods * period_ns

def sampling_period_ns(hz: float, *, name: str = "control_hz") -> int:
    period_ns = 1e9 / positive_number(name, hz)
    if not math.isfinite(period_ns) or (rounded := round(period_ns)) < 1:
        raise ValueError(f"{name}: period must round to at least one finite nanosecond")
    return rounded

def sample_is_fresh(timestamp_ns, max_age_s, now_ns):
    """采集与导出共用时效区间 (now - max_age, now]，零时间戳无效。"""
    # 设备时钟可能是 uint64，先转成有符号整数再与主机时钟比较。
    stamp_ns = (
        timestamp_ns.astype(np.int64, copy=False)
        if isinstance(timestamp_ns, np.ndarray)
        else int(timestamp_ns)
    )
    return (stamp_ns > 0) & (stamp_ns <= now_ns) & (stamp_ns > now_ns - int(max_age_s * 1e9))
