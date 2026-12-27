from itertools import accumulate, pairwise
from math import pi
import numpy as np
from dexmani_real.paths import ASSET_DIR
from dexmani_real.utils import reject_if, require

ARM_DOF = 7
XHAND_FINGER_DOFS = (3, 3, 2, 2, 2)  # SDK 顺序，拇指至小指
XHAND_FINGERS = tuple(slice(a, b) for a, b in pairwise(accumulate(XHAND_FINGER_DOFS, initial=0)))
XHAND_DISTAL_JOINT_IDS = tuple(finger.stop - 1 for finger in XHAND_FINGERS)
HAND_DOF = sum(XHAND_FINGER_DOFS)
ARM_JOINT_SHAPE = (ARM_DOF, )
HAND_JOINT_SHAPE = (HAND_DOF, )

XARM7_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, ARM_DOF + 1))
_THUMB_AND_INDEX = ("thumb_bend_joint", "thumb_rota_joint1", "thumb_rota_joint2", "index_bend_joint")
_FINGER_JOINTS = tuple(f"{finger}_joint{i}" for finger in ("index", "mid", "ring", "pinky") for i in (1, 2))
XHAND_SDK_JOINT_NAMES = tuple(f"right_hand_{name}" for name in _THUMB_AND_INDEX + _FINGER_JOINTS)
ARM_HAND_JOINT_NAMES = XARM7_JOINT_NAMES + XHAND_SDK_JOINT_NAMES
XHAND_FINGERTIP_LINK_NAMES = tuple(f"right_hand_{f}_tip" for f in ("thumb_rota", "index_rota", "mid", "ring", "pinky"))

XHAND_MODEL_DIR = ASSET_DIR / "robots" / "xhand"
XHAND_RIGHT_URDF_PATH = XHAND_MODEL_DIR / "xhand_right.urdf"
XARM7_XHAND_RIGHT_URDF_PATH = XHAND_MODEL_DIR / "xarm7_xhand_right.urdf"

# 本项目 XS1305 的有效控制边界（rad），非所有 xArm7 的通用机械范围。
# 来源：xArm-Python-SDK v1.18.4，xarm/x3/xarm.py 的型号选择及
# xarm/core/config/x_config.py 的 JOINT_LIMITS[7][71305]；不含 SDK 判断容差。
XARM7_HARD_LOWER = (-2 * pi, -2.042035, -2 * pi, -0.10472, -2 * pi, -1.692969, -2 * pi)
XARM7_HARD_UPPER = (2 * pi, 2.024581, 2 * pi, 3.92699, 2 * pi, pi, 2 * pi)
XARM7_RATED_LIMITS = XARM7_HARD_LOWER, XARM7_HARD_UPPER

# 本仓右手 XHand URDF 的 revolute limits，按 SDK ID 排列，单位 rad。
XHAND_RATED_QPOS_MIN_RAD = (0.0, -0.698, 0.0, -0.174) + (0.0, ) * 8
XHAND_RATED_QPOS_MAX_RAD = (1.832, 1.745, 1.745, 0.174) + (1.919, ) * 8

XHAND_RATED_LIMITS = XHAND_RATED_QPOS_MIN_RAD, XHAND_RATED_QPOS_MAX_RAD

XHAND_FEEDBACK_TOLERANCE_RAD = 0.02  # 沿用 XHand 保持时允许的模型边界读数偏差。仅用于判断实测是否可信，不扩展下发范围。

FEEDBACK_POSITION_ROUNDOFF_RAD = 1e-6  # 当前关节范围内 float32 反馈的位置舍入容差（rad），不适用于外部目标。

class HandTargetRejected(ValueError):
    """XHand 目标在发送前被拒绝。"""

class PositionLimitError(ValueError):
    """机械臂目标或参考轨迹越过操作位置限位。"""

def validate_joint_limits(name: str, bounds, rated) -> None:
    lower, upper = map(np.asarray, bounds)
    for limit in (lower, upper):
        require(limit.shape == (len(rated[0]), ) and limit.dtype.kind in "fiu", f"invalid {name} joint limits")
    require((lower < upper).all(), f"{name} must have lower < upper")
    reject_if(((lower < rated[0]) | (upper > rated[1])).any(), f"{name} exceed the rated device envelope")

def _positions(qpos, shape, device) -> np.ndarray:
    values = np.asarray(qpos, dtype=np.float64)
    require(values.shape == shape, f"expected {shape} {device} positions")
    return values

def validate_arm_target(qpos, lower, upper) -> np.ndarray:
    target = _positions(qpos, ARM_JOINT_SHAPE, "xArm")
    require(np.isfinite(target).all(), "nonfinite xArm joint position")
    reject_if(((target < lower) | (target > upper)).any(), "arm target violates joint limits", PositionLimitError)
    return target

def _feedback_limits(limits, tolerance):
    lower, upper = np.asarray(limits)
    return lower - tolerance, upper + tolerance

_FEEDBACK_LIMITS = {
    "arm": _feedback_limits(XARM7_RATED_LIMITS, FEEDBACK_POSITION_ROUNDOFF_RAD),
    "hand": _feedback_limits(XHAND_RATED_LIMITS, XHAND_FEEDBACK_TOLERANCE_RAD)
}

def valid_feedback_positions(name: str, qpos: np.ndarray) -> np.ndarray:
    """按末轴逐关节判断单帧或批量实测。有限闭区间同时排除 NaN 和无穷值。"""
    lower, upper = _FEEDBACK_LIMITS[name]
    return (lower <= qpos) & (qpos <= upper)

def _check_feedback(name, measured, names):
    valid = valid_feedback_positions(name, measured)
    if not valid.all():
        i = valid.argmin()
        raise ValueError(f"{names[i]} measured {measured[i]:.6g} rad outside rated limits")
    return measured

def validate_arm_feedback(qpos) -> np.ndarray:
    measured = _positions(qpos, ARM_JOINT_SHAPE, "xArm")
    return _check_feedback("arm", measured, XARM7_JOINT_NAMES)

def validate_hand_feedback(qpos) -> np.ndarray:
    measured = _positions(qpos, HAND_JOINT_SHAPE, "XHand")
    return _check_feedback("hand", measured, XHAND_SDK_JOINT_NAMES)

def validate_hand_target(qpos, lower, upper) -> np.ndarray:
    try:
        target = _positions(qpos, HAND_JOINT_SHAPE, "XHand")
        require(np.isfinite(target).all(), "nonfinite XHand joint position")
    except (TypeError, ValueError) as exc:
        raise HandTargetRejected(str(exc)) from exc
    if (outside := (target < lower) | (target > upper)).any():
        i = outside.argmax()
        raise HandTargetRejected(f"{XHAND_SDK_JOINT_NAMES[i]}={target[i]} outside [{lower[i]}, {upper[i]}] rad")
    return target

def hand_target_from_feedback(qpos, lower, upper, *, max_step_rad: float) -> np.ndarray:
    """取离实测最近的合法位置。任一关节够不到边界时，本拍没有可行目标。"""
    measured = validate_hand_feedback(qpos)
    target = np.clip(measured, lower, upper)
    if (delta := np.abs(target - measured)).max() > max_step_rad:
        name = XHAND_SDK_JOINT_NAMES[delta.argmax()]
        raise HandTargetRejected(f"{name} requires {delta.max():.5g} rad to enter limits, allowed {max_step_rad:g}")
    return target

def arm_reference_from_feedback(qpos, lower, upper) -> np.ndarray:
    lower, upper = np.asarray(lower), np.asarray(upper)
    tolerance = FEEDBACK_POSITION_ROUNDOFF_RAD
    return np.clip(validate_arm_target(qpos, lower - tolerance, upper + tolerance), lower, upper)
