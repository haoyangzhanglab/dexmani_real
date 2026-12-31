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
    """在拆分臂手目标前检查完整形状，避免切片掩盖维度错误。"""
    actions = np.asarray(values)
    if actions.shape != shape or actions.dtype.kind not in "fiu":
        raise ValueError(f"expected real actions {shape}, got {actions.shape}")

    actions = actions.astype(np.float64, copy=False)
    reject_if(not np.isfinite(actions).all(), "nonfinite policy action")
    return actions

def _correct_roundoff(values, lower, upper, tolerance):
    # 保留超出容差的值，让后续限位检查能拒绝目标。
    within_tolerance = (values >= lower - tolerance) & (values <= upper + tolerance)
    return np.where(within_tolerance, np.clip(values, lower, upper), values)

def correct_model_step(arm, hand, robot, previous_arm, previous_hand, *, action_key: str) -> RobotCommand:
    max_step_rad = robot.target_speeds * (robot.targets.period_ns * 1e-9)

    # 只修正模型直接输出的关节角，避免改变 action_ee 的 IK 解。
    if action_key == "action":
        arm_step_rad = max_step_rad[:ARM_DOF]
        arm = _correct_roundoff(
            arm,
            previous_arm - arm_step_rad,
            previous_arm + arm_step_rad,
            MODEL_ARM_ROUNDOFF_RAD,
        )

    hand_step_rad = max_step_rad[ARM_DOF:]
    hand = _correct_roundoff(
        hand,
        previous_hand - hand_step_rad,
        previous_hand + hand_step_rad,
        MODEL_HAND_ROUNDOFF_RAD,
    )
    return RobotCommand(arm, hand)

def decode_action(action, robot, solver, measured, reference, *, action_key: str):
    action = checked_actions(action, (ACTION_SPECS[action_key].dim,))
    ik_step = None

    # DAgger 的关节策略也会为接管加载 IK，不能靠 solver 判断动作类型。
    if action_key == "action":
        arm_qpos = _correct_roundoff(
            action[:ARM_DOF], robot.arm_lower, robot.arm_upper, MODEL_ARM_ROUNDOFF_RAD,
        )
    else:
        # 容差只用于接收请求，IK 目标仍须位于原工作区内。
        xyz_min, xyz_max = solver.limits.workspace_with_tolerance.T
        reject_if(
            np.any((action[:3] < xyz_min) | (action[:3] > xyz_max)),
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

    # 首步的实测参考要到提交前才能确定。
    previous = robot.targets.last_joint_submission
    if previous is None:
        return RobotCommand(arm_qpos, hand_qpos), ik_step

    command = correct_model_step(
        arm_qpos, hand_qpos, robot,
        previous_arm=previous.command.arm_qpos,
        previous_hand=previous.command.hand_qpos,
        action_key=action_key,
    )
    return command, ik_step
