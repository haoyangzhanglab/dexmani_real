from itertools import accumulate
from math import pi
import numpy as np
from dexmani_real.paths import ASSET_DIR
from dexmani_real.utils import reject_if, require

ARM_DOF = 7
XHAND_FINGER_DOFS = (3, 3, 2, 2, 2)  # SDK 顺序，拇指至小指
XHAND_FINGER_OFFSETS = tuple(accumulate(XHAND_FINGER_DOFS, initial=0))
XHAND_DISTAL_JOINT_IDS = tuple(end - 1 for end in XHAND_FINGER_OFFSETS[1:])
HAND_DOF = XHAND_FINGER_OFFSETS[-1]
ARM_JOINT_SHAPE = (ARM_DOF,)
HAND_JOINT_SHAPE = (HAND_DOF,)

XARM7_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, ARM_DOF + 1))
_THUMB_AND_INDEX = ("thumb_bend_joint", "thumb_rota_joint1", "thumb_rota_joint2", "index_bend_joint")
_FINGER_JOINTS = tuple(f"{finger}_joint{i}" for finger in ("index", "mid", "ring", "pinky") for i in (1, 2))
XHAND_SDK_JOINT_NAMES = tuple(f"right_hand_{name}" for name in _THUMB_AND_INDEX + _FINGER_JOINTS)
JOINT_NAMES = {"arm": XARM7_JOINT_NAMES, "hand": XHAND_SDK_JOINT_NAMES}
ARM_HAND_JOINT_NAMES = XARM7_JOINT_NAMES + XHAND_SDK_JOINT_NAMES
XHAND_FINGERTIP_LINK_NAMES = tuple(
    f"right_hand_{finger}_tip" for finger in ("thumb_rota", "index_rota", "mid", "ring", "pinky")
)

XHAND_MODEL_DIR = ASSET_DIR / "robots" / "xhand"
XHAND_RIGHT_URDF_PATH = XHAND_MODEL_DIR / "xhand_right.urdf"
XARM7_XHAND_RIGHT_URDF_PATH = XHAND_MODEL_DIR / "xarm7_xhand_right.urdf"

RATED_LIMITS = {
    # XS1305，xArm-Python-SDK v1.18.4 的 JOINT_LIMITS[7][71305]，单位 rad。
    "arm": (
        (-2 * pi, -2.042035, -2 * pi, -0.10472, -2 * pi, -1.692969, -2 * pi),
        (2 * pi, 2.024581, 2 * pi, 3.92699, 2 * pi, pi, 2 * pi),
    ),
    # RobotEra XHAND1 MH2.25 右手 URDF，按 SDK ID 排列。
    "hand": (
        (0.0, -0.698, 0.0, -0.174) + (0.0,) * 8,
        (1.832, 1.57, 1.57, 0.174) + (1.919,) * 8,
    ),
}

# 在线与 Raw 验收共用实测容差，下发目标仍须满足原限位。
XHAND_FEEDBACK_TOLERANCE_RAD = 0.02
FEEDBACK_POSITION_ROUNDOFF_RAD = 1e-6  # float32 反馈舍入误差。

class HandTargetRejected(ValueError):
    """XHand 目标在发送前被拒绝。"""

class PositionLimitError(ValueError):
    """机械臂目标或参考轨迹越过操作位置限位。"""

def validate_joint_limits(name: str, bounds) -> None:
    rated = RATED_LIMITS[name]
    lower, upper = map(np.asarray, bounds)
    for limit in (lower, upper):
        require(limit.shape == (len(rated[0]),) and limit.dtype.kind in "fiu", f"invalid {name} joint limits")

    require((lower < upper).all(), f"{name} must have lower < upper")
    reject_if(((lower < rated[0]) | (upper > rated[1])).any(), f"{name} exceed the rated device envelope")

def _positions(name: str, qpos) -> np.ndarray:
    values = np.asarray(qpos, dtype=np.float64)
    shape = (len(JOINT_NAMES[name]),)
    if values.shape != shape:
        device = "xArm" if name == "arm" else "XHand"
        raise ValueError(f"expected {shape} {device} positions")
    return values

def validate_arm_target(qpos, lower, upper) -> np.ndarray:
    target = _positions("arm", qpos)
    require(np.isfinite(target).all(), "nonfinite xArm joint position")
    reject_if(
        ((target < lower) | (target > upper)).any(),
        "arm target violates joint limits", PositionLimitError,
    )
    return target

def _feedback_limits(name, tolerance):
    lower, upper = np.asarray(RATED_LIMITS[name])
    return lower - tolerance, upper + tolerance

_FEEDBACK_LIMITS = {
    "arm": _feedback_limits("arm", FEEDBACK_POSITION_ROUNDOFF_RAD),
    "hand": _feedback_limits("hand", XHAND_FEEDBACK_TOLERANCE_RAD),
}

def valid_feedback_positions(name: str, qpos: np.ndarray) -> np.ndarray:
    """按末轴逐关节判断单帧或批量实测。有限闭区间同时排除 NaN 和无穷值。"""
    lower, upper = _FEEDBACK_LIMITS[name]
    return (lower <= qpos) & (qpos <= upper)

def validate_feedback(name: str, qpos) -> np.ndarray:
    measured = _positions(name, qpos)
    valid = valid_feedback_positions(name, measured)
    if not valid.all():
        joint = valid.argmin()
        lower, upper = RATED_LIMITS[name]
        raise ValueError(
            f"{JOINT_NAMES[name][joint]} measured {measured[joint]:.6g} rad "
            f"({np.degrees(measured[joint]):.2f}°) "
            f"outside rated limits [{lower[joint]}, {upper[joint]}] rad"
        )
    return measured

def validate_hand_target(qpos, lower, upper) -> np.ndarray:
    try:
        target = _positions("hand", qpos)
    except (TypeError, ValueError) as exc:
        raise HandTargetRejected(str(exc)) from exc

    valid = (lower <= target) & (target <= upper)
    if not valid.all():
        joint = valid.argmin()
        raise HandTargetRejected(
            f"{XHAND_SDK_JOINT_NAMES[joint]}={target[joint]} outside [{lower[joint]}, {upper[joint]}] rad"
        )
    return target

def hand_target_from_feedback(qpos, lower, upper, *, max_step_rad: float) -> np.ndarray:
    """取离实测最近的合法位置。任一关节够不到边界时，本拍没有可行目标。"""
    measured = validate_feedback("hand", qpos)
    target = np.clip(measured, lower, upper)

    delta_rad = np.abs(target - measured)
    if (peak_rad := delta_rad.max()) > max_step_rad:
        name = XHAND_SDK_JOINT_NAMES[delta_rad.argmax()]
        raise HandTargetRejected(
            f"{name} requires {peak_rad:.5g} rad to enter limits, allowed {max_step_rad:g}"
        )
    return target

def arm_reference_from_feedback(qpos, lower, upper) -> np.ndarray:
    lower, upper = np.asarray(lower), np.asarray(upper)
    tolerance = FEEDBACK_POSITION_ROUNDOFF_RAD
    return np.clip(validate_arm_target(qpos, lower - tolerance, upper + tolerance), lower, upper)
