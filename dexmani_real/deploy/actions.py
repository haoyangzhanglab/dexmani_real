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
    return RobotCommand(arm, hand), step
