"""统一训练标签和策略输出的动作定义。目标采用绝对关节角，或基座系末端位姿与手指关节角。"""

import time
from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal
import numpy as np
from dexmani_real.geometry.pose import EEF_POSE_DIM, Pose, encode_eef_pose, rot6d_to_quat_wxyz
from dexmani_real.kinematics import IKTargetRejected
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF
from dexmani_real.robots.commands import RobotCommand
from dexmani_real.utils import reject_if

ACTION_SEMANTICS = {
    "arm_action_semantics": "q_goal_first_servo_accepted",
    "hand_action_semantics": "q_goal_sdk_write_acknowledged",
}
OBSERVATION_TIMING = "before_action"
TRAINING_ACTION_SEMANTICS = dict(
    ACTION_SEMANTICS,
    observation_timing=OBSERVATION_TIMING,
    action_semantics="submitted_joint_target",
)

ACTION_BY_MODE = {"joint": "action", "eef": "action_ee"}
ActionSource = Literal["teleop", "expert", "policy"]
ACTION_FIELDS = tuple(ACTION_BY_MODE.values())
ACTION_DIMS = {"action": ARM_DOF + HAND_DOF, "action_ee": EEF_POSE_DIM + HAND_DOF}
_ACTION_GEOMETRY = {"action": "xarm7_rad_xhand_rad", "action_ee": "base_xyz_m_rot6d_xhand_rad"}

# 反归一化会引入舍入误差，按臂、手各自量程留两个 float32 间距。
MODEL_HAND_ROUNDOFF_RAD = 2 * np.finfo(np.float32).eps
MODEL_ARM_ROUNDOFF_RAD = 2 * float(np.spacing(np.float32(2 * np.pi)))

@dataclass(frozen=True, slots=True)
class ActionRequest:
    """控制器提出的原始动作。限速和 IK 都可能使实际目标与请求不同。"""

    source: ActionSource
    values: np.ndarray
    mapping: str | None = None
    request_slot: int = -1
    action_index: int = -1

    def __post_init__(self):
        # 停机后才写盘，先冻结请求，设备回执仍可补全。
        values = np.array(self.values, copy=True)
        values.flags.writeable = False
        object.__setattr__(self, "values", values)

def action_metadata(name: str) -> dict:
    return dict(ACTION_SEMANTICS, observation_timing=OBSERVATION_TIMING, geometry=_ACTION_GEOMETRY[name])

def encode_actions(targets, fields: Collection[str], *, arm_fk):
    labels = {}
    if "action" in fields:
        labels["action"] = targets.astype(np.float32)
    if "action_ee" in fields:
        poses = arm_fk.forward_batch(targets[:, :ARM_DOF])
        labels["action_ee"] = np.concatenate((encode_eef_pose(poses), targets[:, ARM_DOF:]), axis=1, dtype=np.float32)
    return labels

def _correct_roundoff(values, lower, upper, tolerance):
    # 保留超出容差的值，让后续限位检查能拒绝目标。
    within_tolerance = (values >= lower - tolerance) & (values <= upper + tolerance)
    return np.where(within_tolerance, np.clip(values, lower, upper), values)

def correct_model_step(arm, hand, robot, previous_arm, previous_hand, *, joint):
    max_step = robot.target_speeds * (robot.targets.period_ns * 1e-9)
    if joint:
        step = max_step[:ARM_DOF]
        arm = _correct_roundoff(arm, previous_arm - step, previous_arm + step, MODEL_ARM_ROUNDOFF_RAD)

    step = max_step[ARM_DOF:]
    hand = _correct_roundoff(hand, previous_hand - step, previous_hand + step, MODEL_HAND_ROUNDOFF_RAD)
    return RobotCommand(arm, hand)

def decode_action(action, robot, solver, measured, reference):
    action, ik_step = np.asarray(action, dtype=np.float64), None
    if solver is None:
        arm = _correct_roundoff(action[:ARM_DOF], robot.arm_lower, robot.arm_upper, MODEL_ARM_ROUNDOFF_RAD)
    else:
        lo, hi = solver.limits.workspace_with_tolerance.T
        reject_if(np.any((action[:3] < lo) | (action[:3] > hi)), "EEF target outside workspace", IKTargetRejected)
        quat_wxyz = rot6d_to_quat_wxyz(action[3:EEF_POSE_DIM])
        target = Pose(np.clip(action[:3], *solver.limits.workspace.T), quat_wxyz)
        ik_step = solver.prepare_step(
            reference, measured,
            control_ns=time.monotonic_ns(),
            period_s=robot.targets.period_ns * 1e-9,
        )
        arm = solver.solve(target, ik_step)

    hand = _correct_roundoff(action[-HAND_DOF:], robot.hand_lower, robot.hand_upper, MODEL_HAND_ROUNDOFF_RAD)
    if (last := robot.targets.last_joint_submission) is not None:
        return correct_model_step(
            arm, hand, robot,
            last.command.arm_qpos, last.command.hand_qpos,
            joint=solver is None,
        ), ik_step
    return RobotCommand(arm, hand), ik_step
