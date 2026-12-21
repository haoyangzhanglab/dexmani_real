"""xArm7 与 XHand 的模型文件、SDK 关节顺序和位置限位。"""

from itertools import accumulate, pairwise
from math import pi

import numpy as np

from dexmani_real.paths import ASSET_DIR

ARM_DOF = 7
XHAND_FINGER_DOFS = (3, 3, 2, 2, 2)  # SDK 顺序，拇指至小指
XHAND_FINGERS = tuple(slice(a, b) for a, b in pairwise(accumulate(XHAND_FINGER_DOFS, initial=0)))
XHAND_DISTAL_JOINT_IDS = tuple(finger.stop - 1 for finger in XHAND_FINGERS)
HAND_DOF = sum(XHAND_FINGER_DOFS)
ARM_JOINT_SHAPE = (ARM_DOF,)
HAND_JOINT_SHAPE = (HAND_DOF,)

XARM7_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, ARM_DOF + 1))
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
XHAND_FINGERTIP_LINK_NAMES: tuple[str, ...] = (
    "right_hand_thumb_rota_tip",
    "right_hand_index_rota_tip",
    "right_hand_mid_tip",
    "right_hand_ring_tip",
    "right_hand_pinky_tip",
)

XHAND_MODEL_DIR = ASSET_DIR / "robots" / "xhand"
XHAND_RIGHT_URDF_PATH = XHAND_MODEL_DIR / "xhand_right.urdf"
XARM7_XHAND_RIGHT_URDF_PATH = XHAND_MODEL_DIR / "xarm7_xhand_right.urdf"
XARM7_XHAND_SRDF_PATH = XHAND_MODEL_DIR / "xarm7_xhand.srdf"


# 本项目 XS1305 的有效控制边界（rad），非所有 xArm7 的通用机械范围。
# 来源：xArm-Python-SDK v1.18.4，xarm/x3/xarm.py 的型号选择及
# xarm/core/config/x_config.py 的 JOINT_LIMITS[7][71305]；不含 SDK 判断容差。
XARM7_HARD_LOWER = (-2 * pi, -2.042035, -2 * pi, -0.10472, -2 * pi, -1.692969, -2 * pi)
XARM7_HARD_UPPER = (2 * pi, 2.024581, 2 * pi, 3.92699, 2 * pi, pi, 2 * pi)

# 本仓右手 XHand URDF 的 revolute limits，按 SDK ID 排列，单位 rad。
XHAND_RATED_QPOS_MIN_RAD = (0.0, -0.698, 0.0, -0.174, 0.0, 0.0) + (0.0, 0.0) * 3
XHAND_RATED_QPOS_MAX_RAD = (1.832, 1.745, 1.745, 0.174, 1.919, 1.919) + (1.919, 1.919) * 3

XHAND_RATED_LIMITS = XHAND_RATED_QPOS_MIN_RAD, XHAND_RATED_QPOS_MAX_RAD

# 沿用 XHand 保持时允许的模型边界读数偏差。仅用于判断实测是否可信，不扩展下发范围。
XHAND_FEEDBACK_TOLERANCE_RAD = 0.02

# 当前关节范围内 float32 反馈的位置舍入容差（rad），不适用于外部目标。
FEEDBACK_POSITION_ROUNDOFF_RAD = 1e-6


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
    if (lower >= upper).any():
        raise ValueError(f"{name} must have lower < upper")
    if ((lower < rated[0]) | (upper > rated[1])).any():
        raise ValueError(f"{name} exceed the rated device envelope")


def validate_arm_target(qpos, lower, upper) -> np.ndarray:
    target = np.asarray(qpos, dtype=np.float64)
    if target.shape != ARM_JOINT_SHAPE:
        raise ValueError("arm target must have shape (7,)")
    if not np.isfinite(target).all():
        raise ValueError("arm target must be finite")
    if ((target < lower) | (target > upper)).any():
        raise PositionLimitError("arm target violates joint limits")
    return target


def validate_hand_qpos(qpos) -> np.ndarray:
    target = np.asarray(qpos, dtype=np.float64)
    if target.shape != HAND_JOINT_SHAPE:
        raise ValueError(f"XHand qpos requires shape {HAND_JOINT_SHAPE} in SDK order (got {target.shape})")
    finite = np.isfinite(target)
    if not finite.all():
        joints = ", ".join(f"{XHAND_SDK_JOINT_NAMES[i]}={target[i]:g}" for i in np.flatnonzero(~finite))
        raise ValueError(f"XHand qpos has non-finite joints: {joints}")
    return target


def validate_hand_feedback(qpos) -> np.ndarray:
    """按模型范围检查反馈，保留原读数供速度检查、抓握锚定和记录使用。"""
    measured = validate_hand_qpos(qpos)
    deviation = np.maximum(XHAND_RATED_QPOS_MIN_RAD - measured, measured - XHAND_RATED_QPOS_MAX_RAD)
    if deviation.max() > XHAND_FEEDBACK_TOLERANCE_RAD:
        joint = int(deviation.argmax())
        raise ValueError(
            f"XHand 实测 {XHAND_SDK_JOINT_NAMES[joint]}={measured[joint]:.6g} rad "
            f"超出模型范围 {deviation[joint]:.6g} rad"
        )
    return measured


def validate_hand_target(qpos, lower, upper) -> np.ndarray:
    try:
        target = validate_hand_qpos(qpos)
    except (TypeError, ValueError) as exc:
        raise HandTargetRejected(str(exc)) from exc
    outside = (target < lower) | (target > upper)
    if outside.any():
        joints = ", ".join(
            f"{XHAND_SDK_JOINT_NAMES[i]}={target[i]:.12g} not in [{lower[i]:.12g}, {upper[i]:.12g}] rad"
            for i in np.flatnonzero(outside)
        )
        raise HandTargetRejected(f"XHand target violates position limits: {joints}")
    return target


def hand_target_from_feedback(qpos, lower, upper, *, max_step_rad: float) -> np.ndarray:
    """取离实测最近的合法位置。任一关节够不到边界时，本拍没有可行目标。"""
    measured = validate_hand_feedback(qpos)
    target = np.clip(measured, lower, upper)
    delta = np.abs(target - measured)
    if delta.max() > max_step_rad:
        joint = int(delta.argmax())
        raise HandTargetRejected(
            f"{XHAND_SDK_JOINT_NAMES[joint]} 进入操作范围至少需移动 {np.rad2deg(delta[joint]):.3f}°，"
            f"首步最多允许 {np.rad2deg(max_step_rad):.3f}°"
        )
    return target


def arm_reference_from_feedback(qpos, lower, upper) -> np.ndarray:
    """从实测值生成规划起点，只容许边界附近的舍入误差。原始反馈和下发限位均保持不变。"""
    lower, upper = np.asarray(lower), np.asarray(upper)
    tolerance = FEEDBACK_POSITION_ROUNDOFF_RAD
    feedback = validate_arm_target(qpos, lower - tolerance, upper + tolerance)
    return np.clip(feedback, lower, upper)
