"""各模块的配置定义；RealConfig 与 Python 实验文件加载入口位于 config.real。"""

from math import isfinite


def require_positive(config: object, *names: str) -> None:
    """检查配置中不允许为零的标量。单位和设备量程由各配置自己处理。"""
    for name in names:
        value = getattr(config, name)
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{type(config).__name__}.{name} must be finite and positive")
