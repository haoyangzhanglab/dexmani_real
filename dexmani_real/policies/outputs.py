import numpy as np
from dexmani_real.actions import solve_action_ee
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF
from dexmani_real.robots.commands import RobotCommand

# 反归一化会引入舍入误差，按臂、手各自量程留两个 float32 间距。
MODEL_HAND_ROUNDOFF_RAD = 2 * np.finfo(np.float32).eps
MODEL_ARM_ROUNDOFF_RAD = 2 * float(np.spacing(np.float32(2 * np.pi)))

def _correct_roundoff(values, lower, upper, tolerance):
    # 保留超出容差的值，让后续限位检查能拒绝目标。
    within_tolerance = (values >= lower - tolerance) & (values <= upper + tolerance)
    return np.where(within_tolerance, np.clip(values, lower, upper), values)

def correct_model_step(
    arm, hand, robot,
    previous_arm, previous_hand,
    *, action_key: str,
) -> RobotCommand:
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
    # predict 已验证完整窗口，拆分后统一使用控制端精度。
    action = np.asarray(action, dtype=np.float64)
    ik_step = None

    # DAgger 接管也会加载 IK，须按训练字段区分动作类型。
    if action_key == "action":
        arm_qpos = _correct_roundoff(
            action[:ARM_DOF], robot.arm_lower, robot.arm_upper, MODEL_ARM_ROUNDOFF_RAD,
        )
    else:
        arm_qpos, ik_step = solve_action_ee(
            action, solver, measured, reference,
            period_ns=robot.targets.period_ns,
        )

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
