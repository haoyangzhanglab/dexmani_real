"""XHand SDK 状态、SDK / 255 触觉缓存与反馈时效。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from dexmani_real.robot.model import (
    HAND_FINGER_COUNT,
    HAND_JOINT_SHAPE,
    HAND_TACTILE_FORCE_SHAPE,
    HAND_TACTILE_SUM_SHAPE,
    XHAND_TACTILE_SCALE_DIVISOR,
)

TACTILE_CHANNELS = ("aggregate", "dense")

HAND_STATE_DTYPE = np.dtype(
    [
        ("qpos", "<f8", HAND_JOINT_SHAPE),
        ("tactile_aggregate", "<f4", HAND_TACTILE_SUM_SHAPE),
        ("tactile_dense", "<f4", HAND_TACTILE_FORCE_SHAPE),
        # 每种触觉分别保留各指最后有效样本的查询起点，0 表示无有效样本。
        ("tactile_aggregate_timestamp_ns", "<u8", (HAND_FINGER_COUNT,)),
        ("tactile_dense_timestamp_ns", "<u8", (HAND_FINGER_COUNT,)),
        # 过流状态与关节位置共用来源时间，独立于逐指触觉缓存。
        ("overcurrent", "?"),
        ("overcurrent_joint_mask", "?", HAND_JOINT_SHAPE),
        ("timestamp_ns", "<u8"),
    ]
)


class TactileSample(NamedTuple):
    values: np.ndarray
    valid: np.ndarray


@dataclass
class XHandState:
    """设备层快照。每个可用触觉通道保留 SDK 数值与解析时确定的逐指有效性。"""

    qpos: np.ndarray
    timestamp_ns: int
    overcurrent: bool
    overcurrent_joint_mask: np.ndarray
    tactile: dict[str, TactileSample] = field(default_factory=dict)


class XHandFeedback:
    """Owner 的逐指缓存。共享帧与录制、策略使用相同的 SDK / 255 单位。"""

    def __init__(self) -> None:
        self.frame = np.zeros(1, dtype=HAND_STATE_DTYPE)
        self.clear_tactile()

    def clear_tactile(self) -> None:
        for channel in TACTILE_CHANNELS:
            self.frame[f"tactile_{channel}"] = np.nan
            self.frame[f"tactile_{channel}_timestamp_ns"] = 0

    def consume(self, state: XHandState) -> None:
        frame = self.frame[0]
        frame["qpos"] = state.qpos
        frame["overcurrent"] = state.overcurrent
        frame["overcurrent_joint_mask"] = state.overcurrent_joint_mask
        for channel, (values, valid) in state.tactile.items():
            key = f"tactile_{channel}"
            # 掩码沿合力的 XYZ 或分布力的 120×XYZ 广播，缺失指尖保留原值与原时间。
            mask = valid[:, None] if channel == "aggregate" else valid[:, None, None]
            np.divide(values, XHAND_TACTILE_SCALE_DIVISOR, out=frame[key], where=mask)
            frame[f"{key}_timestamp_ns"][valid] = state.timestamp_ns
        frame["timestamp_ns"] = state.timestamp_ns


def tactile_validity(frame, channel, *, max_age_s, now_ns):
    """返回当前时刻的五指有效性，完整模态要求五指均有效。"""
    if frame is None:
        return np.zeros(HAND_FINGER_COUNT, dtype=bool)
    stamps = frame[f"tactile_{channel}_timestamp_ns"][0]
    oldest_ns = max(0, now_ns - int(max_age_s * 1e9))
    return (stamps > oldest_ns) & (stamps <= now_ns)
