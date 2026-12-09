"""校验 Raw 时间与动作契约，读取所选段完整提交的绝对关节目标。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.config.validation import (
    validate_robot_config,
    validate_xhand_target_rate,
)
from dexmani_real.data.raw_reader import RawReader
from dexmani_real.robot.model import ARM_DOF, XARM7_JOINT_NAMES, XHAND_SDK_JOINT_NAMES

if TYPE_CHECKING:
    from dexmani_real.config.real import RealConfig


@dataclass
class Trajectory:
    control_hz: float
    action_arm_joint: np.ndarray
    action_hand_joint: np.ndarray
    raw_start_row: int

    def __len__(self) -> int:
        return len(self.action_arm_joint)


def load_trajectory(episode_path: str | Path, runtime: RealConfig, *, segment: int | None = None) -> Trajectory:
    """读取整段已提交目标，在连接设备前核对操作限位。"""
    validate_robot_config(runtime)
    if not runtime.hand.enabled:
        raise ValueError("replay requires XHand")
    with RawReader(episode_path) as reader:
        timing = reader.read_timing()
        starts = reader.segment_starts
        if not len(starts):
            raise ValueError("replay requires nonempty targets")
        if segment is None and len(starts) == 1:
            segment = 0
        ends = np.r_[starts[1:], reader.num_frames]
        if segment is None or not 0 <= segment < len(starts):
            choices = "; ".join(
                f"{i}: rows [{int(start)}, {int(end)}) ({int(end - start)} rows)"
                for i, (start, end) in enumerate(zip(starts, ends, strict=True))
            )
            raise ValueError(f"select one continuous segment with --segment (zero-based): {choices}")
        start, end = int(starts[segment]), int(ends[segment])
        hz = reader.control_hz
        validate_xhand_target_rate(hz)
        targets = reader.read_action_targets(timing, start=start, stop=end)
    missing = np.flatnonzero(timing["action_arm_publish_ns"][start:end] == 0)
    if missing.size:
        raise ValueError(f"replay requires a submitted target at row {start + missing[0]}")
    lower = np.r_[runtime.arm.joint_limit_lower, runtime.hand.qpos_min_rad]
    upper = np.r_[runtime.arm.joint_limit_upper, runtime.hand.qpos_max_rad]
    outside = (targets < lower) | (targets > upper)
    if outside.any():
        row, joint = np.unravel_index(outside.argmax(), outside.shape)
        name = (*XARM7_JOINT_NAMES, *XHAND_SDK_JOINT_NAMES)[joint]
        raise ValueError(f"replay target at row {start + row}: {name}={targets[row, joint]} outside "
                         f"[{lower[joint]}, {upper[joint]}] rad")
    return Trajectory(hz, targets[:, :ARM_DOF], targets[:, ARM_DOF:], start)
