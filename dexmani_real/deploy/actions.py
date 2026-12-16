"""将检查点的绝对关节或末端动作解码为本拍命令。只有实际提交才能推进 IK 参考。"""

import time

import numpy as np

from dexmani_real.control.ik import IKReference, IKSolver
from dexmani_real.devices.commands import RobotCommand
from dexmani_real.geometry.pose import EEF_POSE_DIM, Pose, rot6d_to_quat_wxyz
from dexmani_real.geometry.robot_model import ARM_DOF, HAND_DOF

# XHand 额定范围内 |q| < 2 rad，最大 float32 间距为 2⁻²³ rad。
# 给训练目标转型和仿射反归一化留两个间距，覆盖 DDIM 构造例的 1.49e-7 rad 端点误差。
MODEL_HAND_ROUNDOFF_RAD = 2 * np.finfo(np.float32).eps


class ActionRejected(ValueError):
    """末端动作在当前约束下无可用关节解。"""


def decode_action(
    action: np.ndarray,
    robot,
    *,
    solver: IKSolver | None,
    measured: np.ndarray,
    reference: IKReference | None,
    period_s: float,
) -> tuple[RobotCommand, np.ndarray | None]:
    """关节模式限制臂目标，末端模式限制笛卡尔位置后求 IK。两种模式共用手部限位策略。"""
    anchor = None
    if solver is None:
        arm = np.clip(action[:ARM_DOF], robot.arm_lower, robot.arm_upper)
    else:
        rotation = rot6d_to_quat_wxyz(action[3:EEF_POSE_DIM])
        target = Pose(np.clip(action[:3], *solver.workspace.T), rotation)
        step = solver.prepare_step(reference, measured, control_ns=time.monotonic_ns(), period_s=period_s)
        result = solver.solve(target, step)
        if result.qpos is None:
            raise ActionRejected(result.reason)
        arm, anchor = result.qpos, step.anchor

    # 只修正端点附近的浮点误差。其余越界值原样传给提交前校验，以记录真实请求。
    hand = action[-HAND_DOF:]
    lower, upper = robot.hand_lower, robot.hand_upper
    near = (hand >= lower - MODEL_HAND_ROUNDOFF_RAD) & (hand <= upper + MODEL_HAND_ROUNDOFF_RAD)
    hand = np.where(near, np.clip(hand, lower, upper), hand)
    return RobotCommand(arm, hand), anchor
