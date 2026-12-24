"""运行时数值检查。"""

from math import inf
from numbers import Real


def positive_number(name: str, value: float | None) -> float:
    """实验参数允许实数，避免将 True 当作 1。"""
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < inf:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)
