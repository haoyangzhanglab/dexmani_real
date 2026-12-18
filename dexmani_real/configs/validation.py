"""实验配置共用的时长、标量和计数校验。"""

from math import inf


def positive_seconds(name: str, value: float) -> float:
    """命令行和实验配置中的有效时长，单位为秒。"""
    if type(value) not in (int, float) or not 0 < value < inf:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def require_positive(config: object, *names: str) -> None:
    """检查配置中不允许为零的标量。单位和设备量程由各配置自己处理。"""
    for name in names:
        if not 0 < getattr(config, name) < inf:
            raise ValueError(f"{type(config).__name__}.{name} must be finite and positive")


def require_nonnegative(config: object, *names: str) -> None:
    for name in names:
        if not 0 <= getattr(config, name) < inf:
            raise ValueError(f"{type(config).__name__}.{name} must be finite and non-negative")


def require_integers(config: object, *names: str, minimum: int) -> None:
    """计数和 SDK 整数参数不接收 bool 或浮点数。"""
    for name in names:
        value = getattr(config, name)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{type(config).__name__}.{name} must be an integer >= {minimum}")
