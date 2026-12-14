"""机器人模型、SDK 关节顺序和设备有效限位。"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np

from dexmani_real import ASSET_DIR

ARM_DOF = 7
HAND_DOF = 12
XARM7_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, ARM_DOF + 1))
HAND_FINGER_COUNT = 5
XHAND_TACTILE_SCALE_DIVISOR = 255.0
XHAND_TACTILE_SENSOR_FINGER_IDS: tuple[int, ...] = (2, 5, 7, 9, 11)
XHAND_FINGERTIP_LINK_NAMES: tuple[str, ...] = (
    "right_hand_thumb_rota_tip",
    "right_hand_index_rota_tip",
    "right_hand_mid_tip",
    "right_hand_ring_tip",
    "right_hand_pinky_tip",
)
TACTILE_POINTS_PER_FINGER = 120
TACTILE_AXIS_COUNT = 3

ARM_JOINT_SHAPE = (ARM_DOF,)
HAND_JOINT_SHAPE = (HAND_DOF,)
HAND_TACTILE_SUM_SHAPE = (HAND_FINGER_COUNT, TACTILE_AXIS_COUNT)
HAND_TACTILE_FORCE_SHAPE = (
    HAND_FINGER_COUNT,
    TACTILE_POINTS_PER_FINGER,
    TACTILE_AXIS_COUNT,
)

XHAND_SDK_JOINT_NAMES: tuple[str, ...] = (
    "right_hand_thumb_bend_joint",
    "right_hand_thumb_rota_joint1",
    "right_hand_thumb_rota_joint2",
    "right_hand_index_bend_joint",
    "right_hand_index_joint1",
    "right_hand_index_joint2",
    "right_hand_mid_joint1",
    "right_hand_mid_joint2",
    "right_hand_ring_joint1",
    "right_hand_ring_joint2",
    "right_hand_pinky_joint1",
    "right_hand_pinky_joint2",
)

XHAND_MODEL_DIR = ASSET_DIR / "robots" / "xhand"
XHAND_RIGHT_URDF_PATH = XHAND_MODEL_DIR / "xhand_right.urdf"
XARM7_XHAND_RIGHT_URDF_PATH = XHAND_MODEL_DIR / "xarm7_xhand_right.urdf"
XARM7_XHAND_SRDF_PATH = XHAND_MODEL_DIR / "xarm7_xhand.srdf"


# 本项目 XS1305 的有效控制边界（rad），非所有 xArm7 的通用机械范围。
# 来源：xArm-Python-SDK v1.18.4，xarm/x3/xarm.py 的型号选择及
# xarm/core/config/x_config.py 的 JOINT_LIMITS[7][71305]；不含 SDK 判断容差。
XARM7_HARD_LOWER = (
    -2 * pi, -2.042035, -2 * pi, -0.10472,
    -2 * pi, -1.692969, -2 * pi,
)
XARM7_HARD_UPPER = (
    2 * pi, 2.024581, 2 * pi, 3.92699,
    2 * pi, pi, 2 * pi,
)

# 本仓右手 XHand URDF 的 revolute limits，按 SDK ID 排列，单位 rad。
XHAND_RATED_QPOS_MIN_RAD: tuple[float, ...] = (
    0.0,
    -0.698,
    0.0,
    -0.174,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
)


XHAND_RATED_QPOS_MAX_RAD: tuple[float, ...] = (
    1.832,
    1.745,
    1.745,
    0.174,
    1.919,
    1.919,
    1.919,
    1.919,
    1.919,
    1.919,
    1.919,
    1.919,
)


# 当前关节范围内 float32 反馈的位置舍入容差（rad），不适用于外部目标。
FEEDBACK_POSITION_ROUNDOFF_RAD = 1e-6


@dataclass(frozen=True)
class RobotState:
    """来自设备进程的臂手实测快照。保留各自的采样时间，禁用手部时 hand 为 None。"""

    arm: np.ndarray
    hand: np.ndarray | None


class HandTargetRejected(ValueError):
    """XHand 目标在发送前被拒绝。"""


class PositionLimitError(ValueError):
    """机械臂目标或参考轨迹越过操作位置限位。"""


def validate_joint_limits(name: str, bounds, rated) -> None:
    """操作限位只能在对应设备的关节范围内收窄。"""
    limits = np.asarray(bounds)
    dof = len(rated[0])
    if limits.shape != (2, dof) or limits.dtype.kind not in "iuf" or not np.isfinite(limits).all():
        raise ValueError(f"{name} must each contain {dof} finite values")
    lower, upper = limits
    if np.any(lower >= upper):
        raise ValueError(f"{name} must have lower < upper")
    if np.any(lower < rated[0]) or np.any(upper > rated[1]):
        raise ValueError(f"{name} exceed the rated device envelope")


def validate_arm_target(qpos, lower, upper) -> np.ndarray:
    target = np.asarray(qpos, dtype=np.float64)
    if target.shape != ARM_JOINT_SHAPE:
        raise ValueError("arm target must have shape (7,)")
    if not np.all(np.isfinite(target)):
        raise ValueError("arm target must be finite")
    if np.any(target < lower) or np.any(target > upper):
        raise PositionLimitError("arm target violates joint limits")
    return target


def arm_reference_from_feedback(qpos, lower, upper) -> np.ndarray:
    """由实测反馈生成规划起点；仅归一边界附近的 float32 微小越界。"""
    lower, upper = np.asarray(lower), np.asarray(upper)
    feedback = validate_arm_target(
        qpos, lower - FEEDBACK_POSITION_ROUNDOFF_RAD, upper + FEEDBACK_POSITION_ROUNDOFF_RAD,
    )
    return np.clip(feedback, lower, upper)


def hand_reference_from_feedback(qpos, lower, upper) -> np.ndarray:
    """仅归一实测手部参考的舍入越界，原反馈保持不变。"""
    lower, upper = np.asarray(lower), np.asarray(upper)
    feedback = validate_hand_target(
        qpos, lower - FEEDBACK_POSITION_ROUNDOFF_RAD, upper + FEEDBACK_POSITION_ROUNDOFF_RAD,
    )
    return np.clip(feedback, lower, upper)


def validate_hand_qpos(qpos) -> np.ndarray:
    target = np.asarray(qpos, dtype=np.float64)
    if target.shape != HAND_JOINT_SHAPE:
        raise ValueError(f"XHand qpos requires shape {HAND_JOINT_SHAPE} in SDK order (got {target.shape})")
    finite = np.isfinite(target)
    if not finite.all():
        joints = ", ".join(f"{XHAND_SDK_JOINT_NAMES[i]}={target[i]:g}" for i in np.flatnonzero(~finite))
        raise ValueError(f"XHand qpos has non-finite joints: {joints}")
    return target


def validate_hand_target(qpos, lower, upper) -> np.ndarray:
    try:
        target = validate_hand_qpos(qpos)
    except (TypeError, ValueError) as exc:
        raise HandTargetRejected(str(exc)) from exc
    lower, upper = np.asarray(lower), np.asarray(upper)
    outside = (target < lower) | (target > upper)
    if outside.any():
        joints = ", ".join(
            f"{XHAND_SDK_JOINT_NAMES[i]}={target[i]:.12g} not in [{lower[i]:.12g}, {upper[i]:.12g}] rad"
            for i in np.flatnonzero(outside)
        )
        raise HandTargetRejected(f"XHand target violates position limits: {joints}")
    return target
