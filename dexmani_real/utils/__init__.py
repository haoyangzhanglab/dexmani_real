import logging
import math
import sys
from datetime import datetime, timezone
from numbers import Real
from typing import TypeVar
import numpy as np

logger = logging.getLogger("dexmani_real")
T = TypeVar("T")

# 控制线程等待输入或回执时仍需定期检查反馈与取消。
SERVICE_POLL_S = 0.005
INITIAL_STATE_TIMEOUT_S = 1.0
CONTINUITY_FACTOR = 1.5

def fields(names: str, dtype):
    return [(name, dtype) for name in names.split()]

def require_value(value: T | None, message: str, error=ValueError) -> T:
    if value is None:
        raise error(message)
    return value

def require(valid, message, error=ValueError) -> None:
    if not valid:
        raise error(message)

def reject_if(invalid, message, error=ValueError) -> None:
    if invalid:
        raise error(message)

def positive_number(name: str, value: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < math.inf:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)

def configure_logging() -> None:
    logging.basicConfig(
        stream=sys.stdout,
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(module)s: %(message)s",
        datefmt="%H:%M:%S",
    )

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

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

def next_tick_ns(planned_ns: int, period_ns: int, now_ns: int) -> int:
    # 错过的控制拍不再追发，以免压缩指令间隔。
    periods = (now_ns - planned_ns) // period_ns + 1
    return planned_ns + periods * period_ns

def sampling_period_ns(hz: float) -> int:
    period_ns = 1e9 / positive_number("frequency", hz)
    if not math.isfinite(period_ns) or (rounded := round(period_ns)) < 1:
        raise ValueError("period must round to at least one finite nanosecond")
    return rounded

def sample_is_fresh(timestamp_ns, max_age_s, now_ns):
    """采集与导出共用时效区间 (now - max_age, now]，零时间戳无效。"""
    # 设备时钟可能是 uint64，先统一为有符号整数再比较。
    stamp_ns: int | np.ndarray
    if isinstance(timestamp_ns, np.ndarray):
        stamp_ns = timestamp_ns.astype(np.int64, copy=False)
    else:
        stamp_ns = int(timestamp_ns)

    return (stamp_ns > 0) & (stamp_ns <= now_ns) & (stamp_ns > now_ns - int(max_age_s * 1e9))
