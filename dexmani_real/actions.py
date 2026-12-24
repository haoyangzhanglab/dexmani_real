"""统一训练标签和策略输出的动作定义。目标采用绝对关节角，或基座系末端位姿与手指关节角。"""

from __future__ import annotations

import time
from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.geometry.pose import EEF_POSE_DIM, Pose, encode_eef_pose, rot6d_to_quat_wxyz
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF
from dexmani_real.robots.commands import RobotCommand

if TYPE_CHECKING:
    from dexmani_real.kinematics.differential_ik import DifferentialIK, IKReference, IKStep
    from dexmani_real.kinematics.forward import XArm7Kinematics

ACTION_SEMANTICS = {
    "arm_action_semantics": "q_goal_first_servo_accepted",
    "hand_action_semantics": "q_goal_sdk_write_acknowledged",
}
TRAINING_ACTION_SEMANTICS = {
    "observation_timing": "before_action",
    "action_semantics": "submitted_joint_target",
    **ACTION_SEMANTICS,
}
ACTION_BY_MODE = {"joint": "action", "eef": "action_ee"}
ActionSource = Literal["teleop", "expert", "policy"]
ACTION_FIELDS = tuple(ACTION_BY_MODE.values())
ACTION_DIMS = {"action": ARM_DOF + HAND_DOF, "action_ee": EEF_POSE_DIM + HAND_DOF}
_ACTION_GEOMETRY = {"action": "xarm7_rad_xhand_rad", "action_ee": "base_xyz_m_rot6d_xhand_rad"}

# 为反归一化保留各设备关节量程内的两个 float32 间距。
MODEL_HAND_ROUNDOFF_RAD = 2 * np.finfo(np.float32).eps
MODEL_ARM_ROUNDOFF_RAD = 2 * float(np.spacing(np.float32(2 * np.pi)))


@dataclass(frozen=True, slots=True)
class ActionRequest:
    """控制器提出的原始动作。限速、IK 或重发都可能使实际目标与请求不同。"""

    source: ActionSource
    values: np.ndarray
    mapping: str | None = None
    resend: bool = False
    request_slot: int = -1
    action_index: int = -1

    def __post_init__(self):
        # 写盘发生在停机后。请求要保留当时的值，提交回执则留给设备继续补全。
        values = np.array(self.values, copy=True)
        values.flags.writeable = False
        object.__setattr__(self, "values", values)


def action_metadata(name: str) -> dict:
    """训练和部署必须同时匹配几何表示及提交确认条件。"""
    return {
        "schema_version": SCHEMA_VERSION,
        "observation_timing": TRAINING_ACTION_SEMANTICS["observation_timing"],
        **ACTION_SEMANTICS,
        "geometry": _ACTION_GEOMETRY[name],
    }


def encode_actions(
    targets: np.ndarray, fields: Collection[str], *, arm_fk: XArm7Kinematics | None = None
) -> dict[str, np.ndarray]:
    """只编码回执合格的提交目标。用实测关节做 FK 会把跟踪滞后引入监督。"""
    labels = {}
    if "action" in fields:
        labels["action"] = targets.astype(np.float32)
    if "action_ee" in fields:
        if arm_fk is None:
            raise ValueError("action_ee requires xArm7 forward kinematics")
        poses = arm_fk.forward_batch(targets[:, :ARM_DOF])
        labels["action_ee"] = np.concatenate((encode_eef_pose(poses), targets[:, ARM_DOF:]), axis=1, dtype=np.float32)
    return labels


class ActionRejected(ValueError):
    """模型动作不可用，不能提交。"""


def _correct_roundoff(values, lower, upper, tolerance):
    """仅修正端点舍入，真实越界值原样交给设备入口拒绝并记录。"""
    near = (values >= lower - tolerance) & (values <= upper + tolerance)
    return np.where(near, np.clip(values, lower, upper), values)


def correct_model_step(arm, hand, robot, previous_arm, previous_hand, *, joint):
    """连续限速时前次修正会传递。仅吸收各设备量程内的 float32 舍入误差。"""
    limits = robot.target_speeds * (robot.targets.period_ns * 1e-9)
    if joint:
        step = limits[:ARM_DOF]
        arm = _correct_roundoff(arm, previous_arm - step, previous_arm + step, MODEL_ARM_ROUNDOFF_RAD)
    step = limits[ARM_DOF:]
    hand = _correct_roundoff(hand, previous_hand - step, previous_hand + step, MODEL_HAND_ROUNDOFF_RAD)
    return RobotCommand(arm, hand)


def decode_action(
    action: np.ndarray, robot, *, solver: DifferentialIK | None, measured: np.ndarray, reference: IKReference | None
) -> tuple[RobotCommand, IKStep | None]:
    """PolicyRuntime 已核对整段形状和有限值。这里只处理端点舍入与末端 IK。"""
    action = np.asarray(action, dtype=np.float64)
    step = None
    if solver is None:
        arm = _correct_roundoff(action[:ARM_DOF], robot.arm_lower, robot.arm_upper, MODEL_ARM_ROUNDOFF_RAD)
    else:
        lo, hi = solver.limits.workspace_with_tolerance.T
        if np.any((action[:3] < lo) | (action[:3] > hi)):
            raise ActionRejected("EEF position outside workspace tolerance")
        rotation = rot6d_to_quat_wxyz(action[3:EEF_POSE_DIM])
        target = Pose(np.clip(action[:3], *solver.limits.workspace.T), rotation)
        step = solver.prepare_step(
            reference, measured, control_ns=time.monotonic_ns(), period_s=robot.targets.period_ns * 1e-9
        )
        result = solver.solve(target, step)
        if result.qpos is None:
            raise ActionRejected(result.reason)
        arm = result.qpos

    hand = _correct_roundoff(action[-HAND_DOF:], robot.hand_lower, robot.hand_upper, MODEL_HAND_ROUNDOFF_RAD)
    last = robot.targets.last_joint_submission
    if last is not None:
        return correct_model_step(
            arm, hand, robot, last.command.arm_qpos, last.command.hand_qpos, joint=solver is None
        ), step
    return RobotCommand(arm, hand), step
