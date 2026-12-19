"""实验配置共用的时长、标量和计数校验。"""

from math import inf
from numbers import Integral, Real

import numpy as np


def config_values(value):
    """在归档边界将实验配置中的实数和向量转换成 JSON、YAML 共用的值。"""
    if isinstance(value, dict):
        return {key: config_values(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return config_values(value.tolist())
    if isinstance(value, (tuple, list)):
        return [config_values(item) for item in value]
    if isinstance(value, Real) and not isinstance(value, bool):
        return int(value) if isinstance(value, Integral) else float(value)
    return value


def positive_number(name: str, value: float) -> float:
    """实验参数允许实数，避免将 True 当作 1。"""
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < inf:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def require_positive(config: object, *names: str) -> None:
    """检查配置中不允许为零的标量。单位和设备量程由各配置自己处理。"""
    for name in names:
        positive_number(f"{type(config).__name__}.{name}", getattr(config, name))


def require_nonnegative(config: object, *names: str) -> None:
    for name in names:
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, Real) or not 0.0 <= float(value) < inf:
            raise ValueError(f"{type(config).__name__}.{name} must be finite and non-negative")


def require_integers(config: object, *names: str, minimum: int) -> None:
    """计数和 SDK 整数参数不接收 bool 或浮点数。"""
    for name in names:
        value = getattr(config, name)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{type(config).__name__}.{name} must be an integer >= {minimum}")
