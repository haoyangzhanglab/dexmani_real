"""策略部署入口共用的 argparse 参数类型。"""

import argparse
import math


def positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def nonnegative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return value


def duration_budget(raw: str) -> float | None:
    if raw.lower() == "none":
        return None
    try:
        seconds = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a duration in seconds or 'none'") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("duration must be finite and positive, or 'none'")
    return seconds
