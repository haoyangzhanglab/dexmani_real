"""动作映射只生成目标，实际发送由运行层控制。"""

from dataclasses import dataclass

import numpy as np

from dexmani_real.control.ik import IKDiagnostics, IKSolver
from dexmani_real.geometry.pose import Pose


class StartPoseRejected(ValueError):
    """实测姿态无法建立有界控制参考，本段结束后设备会话可继续使用。"""


@dataclass(frozen=True)
class ActionResult:
    arm_qpos: np.ndarray | None
    hand_qpos: np.ndarray | None
    rejection_reason: str | None = None
    # 投影后的笛卡尔目标；Teleop 仅在公共提交正常返回后更新 EMA。
    eef_pose: Pose | None = None
    ik_diagnostics: IKDiagnostics | None = None


class ActionMapper:
    def __init__(self, mode, runtime):
        arm = runtime.arm
        self.joint_limits = np.column_stack((arm.joint_limit_lower, arm.joint_limit_upper))
        self.solver = None
        if mode == "eef":
            self.solver = IKSolver(
                arm, runtime.environment, target_speed=np.deg2rad(runtime.motion.ik_target_speed_deg_s),
            )
        elif mode != "joint":
            raise ValueError("action mode must be joint or eef")

    def map_joint(self, arm, hand):
        """将策略的机械臂关节目标投影到操作范围。"""
        target = np.clip(arm, self.joint_limits[:, 0], self.joint_limits[:, 1])
        return ActionResult(target, hand)

    def map_eef(self, pose: Pose, hand, reference):
        _, command, anchor, h = reference
        if self.solver is None:
            raise ValueError("EEF mapping requires an online IK solver")
        # 两个调用方均交出刚构造的临时 Pose；位置与四元数已在构造时检查。
        workspace = self.solver.workspace
        pose.p = np.clip(pose.p, workspace[:, 0], workspace[:, 1])
        result = self.solver.solve(pose, command, anchor, h=h)
        return ActionResult(
            result.qpos,
            hand,
            rejection_reason=result.reason,
            eef_pose=pose,
            ik_diagnostics=result.diagnostics,
        )
