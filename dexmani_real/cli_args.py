"""策略部署入口共用的 argparse 参数类型。"""

import argparse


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
    return None if raw.lower() == "none" else float(raw)
