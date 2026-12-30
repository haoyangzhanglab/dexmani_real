import time
import numpy as np
from dexmani_real.actions import ACTION_SPECS
from dexmani_real.geometry.pose import EEF_POSE_DIM, Pose, rot6d_to_quat_wxyz
from dexmani_real.kinematics import IKTargetRejected
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF
from dexmani_real.robots.commands import RobotCommand
from dexmani_real.utils import reject_if

# 反归一化会引入舍入误差，按臂、手各自量程留两个 float32 间距。
MODEL_HAND_ROUNDOFF_RAD = 2 * np.finfo(np.float32).eps
MODEL_ARM_ROUNDOFF_RAD = 2 * float(np.spacing(np.float32(2 * np.pi)))

def checked_actions(values, shape: tuple[int, ...]) -> np.ndarray:
    """先检查完整物理动作，避免首尾切片吞掉多余元素或重叠。"""
    actions = np.asarray(values)
    reject_if(
        actions.shape != shape or actions.dtype.kind not in "fiu",
        f"expected real actions {shape}, got {actions.shape}",
    )
    actions = actions.astype(np.float64, copy=False)
    reject_if(not np.isfinite(actions).all(), "nonfinite policy action")
    return actions

def _correct_roundoff(values, lower, upper, tolerance):
    # 保留超出容差的值，让后续限位检查能拒绝目标。
    within_tolerance = (values >= lower - tolerance) & (values <= upper + tolerance)
    return np.where(within_tolerance, np.clip(values, lower, upper), values)

def correct_model_step(arm, hand, robot, previous_arm, previous_hand, *, joint):
    max_step_rad = robot.target_speeds * (robot.targets.period_ns * 1e-9)
    if joint:
        arm_step_rad = max_step_rad[:ARM_DOF]
        arm = _correct_roundoff(
            arm, previous_arm - arm_step_rad, previous_arm + arm_step_rad, MODEL_ARM_ROUNDOFF_RAD,
        )

    hand_step_rad = max_step_rad[ARM_DOF:]
    hand = _correct_roundoff(
        hand, previous_hand - hand_step_rad, previous_hand + hand_step_rad, MODEL_HAND_ROUNDOFF_RAD,
    )
    return RobotCommand(arm, hand)

def decode_action(action, robot, solver, measured, reference):
    spec = ACTION_SPECS["action" if solver is None else "action_ee"]
    action = checked_actions(action, (spec.dim,))
    ik_step = None

    if solver is None:
        arm_qpos = _correct_roundoff(
            action[:ARM_DOF], robot.arm_lower, robot.arm_upper, MODEL_ARM_ROUNDOFF_RAD,
        )
    else:
        # 容差只用于判断是否拒绝请求，传给 IK 的位置仍须裁剪到原工作区。
        lower, upper = solver.limits.workspace_with_tolerance.T
        reject_if(
            np.any((action[:3] < lower) | (action[:3] > upper)),
            "EEF target outside workspace",
            IKTargetRejected,
        )
        quat_wxyz = rot6d_to_quat_wxyz(action[3:EEF_POSE_DIM])
        target = Pose(np.clip(action[:3], *solver.limits.workspace.T), quat_wxyz)

        ik_step = solver.prepare_step(
            reference, measured,
            control_ns=time.monotonic_ns(),
            period_s=robot.targets.period_ns * 1e-9,
        )
        arm_qpos = solver.solve(target, ik_step)

    hand_qpos = _correct_roundoff(
        action[-HAND_DOF:], robot.hand_lower, robot.hand_upper, MODEL_HAND_ROUNDOFF_RAD,
    )
    last = robot.targets.last_joint_submission
    if last is None:
        return RobotCommand(arm_qpos, hand_qpos), ik_step

    command = correct_model_step(
        arm_qpos, hand_qpos, robot,
        last.command.arm_qpos, last.command.hand_qpos,
        joint=solver is None,
    )
    return command, ik_step
