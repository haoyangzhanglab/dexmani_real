"""从 YAML 读取随包基线和实验覆盖项，归档时统一转换成可序列化的值。"""

from dataclasses import fields, is_dataclass
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import yaml

from dexmani_real.paths import PRESET_DIR


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # 同一参数写两次通常是合并实验配置时的笔误，不能静默改变控制行为。
        values = super().construct_mapping(node, deep=deep)
        if len(values) != len(node.value) or not all(isinstance(k, str) for k in values):
            raise ValueError(f"expected unique string keys near line {node.start_mark.line + 1}")
        return values


def read_yaml(path: Path) -> dict:
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a YAML mapping")
    return data


def config_values(value):
    """在归档边界将实验配置中的实数和向量转换成 JSON、YAML 共用的值。"""
    if is_dataclass(value):
        return {field.name: config_values(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: config_values(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return config_values(value.tolist())
    if isinstance(value, (tuple, list)):
        return [config_values(item) for item in value]
    if isinstance(value, Real) and not isinstance(value, bool):
        return int(value) if isinstance(value, Integral) else float(value)
    return value


DEFAULTS = read_yaml(PRESET_DIR / "defaults.yaml")
DEVICES = read_yaml(PRESET_DIR / "devices.yaml")
