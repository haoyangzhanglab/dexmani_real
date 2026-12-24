"""不可变配置中标量、计数与可关闭代价的共用校验。"""

from dataclasses import fields
from math import inf
from numbers import Real

from dexmani_real.utils.validation import positive_number


def require_positive(config: object, *names: str) -> None:
    """检查配置中不允许为零的标量。单位和设备量程由各配置自己处理。"""
    for name in names:
        positive_number(f"{type(config).__name__}.{name}", getattr(config, name))


def require_nonnegative(config: object, *names: str) -> None:
    for name in names:
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, Real) or not 0.0 <= float(value) < inf:
            raise ValueError(f"{type(config).__name__}.{name} must be finite and non-negative")


def require_positive_floats(config, *, allow_zero: tuple[str, ...] = ()) -> None:
    """整组连续参数默认须为正。可关闭的代价或增益才允许为零，计数另行校验。"""
    require_nonnegative(config, *allow_zero)
    names = (f.name for f in fields(config) if f.type is float and f.name not in allow_zero)
    require_positive(config, *names)


def require_integers(config: object, *names: str, minimum: int) -> None:
    """计数和 SDK 整数参数不接收 bool 或浮点数。"""
    for name in names:
        value = getattr(config, name)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{type(config).__name__}.{name} must be an integer >= {minimum}")
