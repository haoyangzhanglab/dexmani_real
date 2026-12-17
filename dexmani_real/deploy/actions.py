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
# xArm7 的额定范围达到 ±2π，同样只允许两个 float32 间距。
MODEL_ARM_ROUNDOFF_RAD = 2 * float(np.spacing(np.float32(2 * np.pi)))


class ActionRejected(ValueError):
    """模型动作不可用，不能提交。"""


def _correct_roundoff(values, lower, upper, tolerance):
    """仅修正端点舍入，真实越界值原样交给设备入口拒绝并记录。"""
    near = (values >= lower - tolerance) & (values <= upper + tolerance)
    return np.where(near, np.clip(values, lower, upper), values)


def decode_action(
    action: np.ndarray,
    robot,
    *,
    solver: IKSolver | None,
    measured: np.ndarray,
    reference: IKReference | None,
    period_s: float,
) -> tuple[RobotCommand, np.ndarray | None]:
    """关节模式不截断大幅越界；末端模式仅将容差带内的请求投回工作区。"""
    action = np.asarray(action, dtype=np.float64)
    expected = (ARM_DOF if solver is None else EEF_POSE_DIM) + HAND_DOF
    if action.shape != (expected,) or not np.isfinite(action).all():
        raise ActionRejected(f"expected {expected} finite action values")
    anchor = None
    if solver is None:
        arm = _correct_roundoff(action[:ARM_DOF], robot.arm_lower, robot.arm_upper, MODEL_ARM_ROUNDOFF_RAD)
    else:
        lo, hi = solver.workspace_with_tolerance.T
        if np.any((action[:3] < lo) | (action[:3] > hi)):
            raise ActionRejected("EEF position outside workspace tolerance")
        rotation = rot6d_to_quat_wxyz(action[3:EEF_POSE_DIM])
        target = Pose(np.clip(action[:3], *solver.workspace.T), rotation)
        step = solver.prepare_step(reference, measured, control_ns=time.monotonic_ns(), period_s=period_s)
        result = solver.solve(target, step)
        if result.qpos is None:
            raise ActionRejected(result.reason)
        arm, anchor = result.qpos, step.anchor

    hand = _correct_roundoff(action[-HAND_DOF:], robot.hand_lower, robot.hand_upper, MODEL_HAND_ROUNDOFF_RAD)
    return RobotCommand(arm, hand), anchor
