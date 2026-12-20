"""将检查点的绝对关节或末端动作解码为本拍命令。只有实际提交才能推进 IK 参考。"""

import time

import numpy as np

from dexmani_real.control.ik import IKReference, IKSolver, IKStep
from dexmani_real.devices.commands import RobotCommand
from dexmani_real.geometry.pose import EEF_POSE_DIM, Pose, rot6d_to_quat_wxyz
from dexmani_real.geometry.robot_model import ARM_DOF, HAND_DOF

# 为反归一化保留各设备关节量程内的两个 float32 间距。
MODEL_HAND_ROUNDOFF_RAD = 2 * np.finfo(np.float32).eps
MODEL_ARM_ROUNDOFF_RAD = 2 * float(np.spacing(np.float32(2 * np.pi)))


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
    action: np.ndarray, robot, *, solver: IKSolver | None, measured: np.ndarray, reference: IKReference | None
) -> tuple[RobotCommand, IKStep | None]:
    """PolicyRuntime 已核对整段形状和有限值。这里只处理端点舍入与末端 IK。"""
    action = np.asarray(action, dtype=np.float64)
    step = None
    if solver is None:
        arm = _correct_roundoff(action[:ARM_DOF], robot.arm_lower, robot.arm_upper, MODEL_ARM_ROUNDOFF_RAD)
    else:
        lo, hi = solver.workspace_with_tolerance.T
        if np.any((action[:3] < lo) | (action[:3] > hi)):
            raise ActionRejected("EEF position outside workspace tolerance")
        rotation = rot6d_to_quat_wxyz(action[3:EEF_POSE_DIM])
        target = Pose(np.clip(action[:3], *solver.workspace.T), rotation)
        step = solver.prepare_step(
            reference, measured, control_ns=time.monotonic_ns(), period_s=robot.targets.period_ns * 1e-9
        )
        result = solver.solve(target, step)
        if result.qpos is None:
            raise ActionRejected(result.reason)
        arm = result.qpos

    hand = _correct_roundoff(action[-HAND_DOF:], robot.hand_lower, robot.hand_upper, MODEL_HAND_ROUNDOFF_RAD)
    last = robot.targets.last
    if last is not None and last.command.hand_qpos is not None:
        return correct_model_step(
            arm, hand, robot, last.command.arm_qpos, last.command.hand_qpos, joint=solver is None
        ), step
    return RobotCommand(arm, hand), step
