"""绝对动作约定。机械臂用关节角或基座系末端位姿，手指始终用关节角。"""

import time
from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple
import numpy as np
from dexmani_real.geometry.pose import EEF_POSE_DIM, Pose, eef_pose_columns, rot6d_to_quat_wxyz
from dexmani_real.kinematics import IKTargetRejected
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF
from dexmani_real.utils import reject_if

if TYPE_CHECKING:
    from dexmani_real.kinematics.differential_ik import DifferentialIK, IKReference, IKStep

ActionSource = Literal["teleop", "expert", "policy"]

ACTION_SEMANTICS = {
    "arm_action_semantics": "q_goal_first_servo_accepted",
    "hand_action_semantics": "q_goal_sdk_write_acknowledged",
}

class ActionSpec(NamedTuple):
    dim: int
    geometry: str

ACTION_SPECS = {
    "action": ActionSpec(ARM_DOF + HAND_DOF, "xarm7_rad_xhand_rad"),
    "action_ee": ActionSpec(EEF_POSE_DIM + HAND_DOF, "base_xyz_m_rot6d_xhand_rad"),
}

@dataclass(frozen=True, slots=True)
class ActionRequest:
    """保留控制器的原始请求，便于和 IK、限速后的提交目标对照。"""

    source: ActionSource
    values: np.ndarray
    mapping: str | None = None
    request_slot: int = -1
    action_index: int = -1

    def __post_init__(self) -> None:
        # 写盘前控制器可能复用输出数组，frozen 只保护字段绑定。
        values = np.array(self.values, copy=True)
        values.flags.writeable = False
        object.__setattr__(self, "values", values)

def action_metadata(name: str) -> dict[str, str]:
    return dict(
        ACTION_SEMANTICS,
        observation_timing="before_action",
        action_semantics="submitted_joint_target",
        geometry=ACTION_SPECS[name].geometry,
    )

def encode_actions(targets: np.ndarray, fields: Collection[str], *, arm_fk) -> dict[str, np.ndarray]:
    """将通过回执检查的关节目标 [T, 19] 编码为 float32 训练标签。"""
    labels = {}
    if "action" in fields:
        labels["action"] = targets.astype(np.float32)

    if "action_ee" in fields:
        # 从同一批提交目标做正运动学，避免把 IK 前的请求位姿当作标签。
        base_from_eef = arm_fk.forward_batch(targets[:, :ARM_DOF])
        labels["action_ee"] = np.concatenate(
            (*eef_pose_columns(base_from_eef), targets[:, ARM_DOF:]),
            axis=1,
            dtype=np.float32,
        )

    return labels

def solve_action_ee(
    action: np.ndarray, solver: "DifferentialIK",
    measured: np.ndarray, reference: "IKReference | None",
    *, period_ns: int, control_ns: int | None = None,
) -> tuple[np.ndarray, "IKStep"]:
    """将基座系 xyz 和 rot6d 转为单拍臂目标。离线试算传入模拟时钟。"""
    # 容差只用于接收请求，IK 目标仍须位于原工作区内。
    xyz_min, xyz_max = solver.limits.workspace_with_tolerance.T
    xyz_m = action[:3]
    reject_if(
        np.any((xyz_m < xyz_min) | (xyz_m > xyz_max)),
        "EEF target outside workspace",
        IKTargetRejected,
    )
    quat_wxyz = rot6d_to_quat_wxyz(action[3:EEF_POSE_DIM])
    target = Pose(np.clip(xyz_m, *solver.limits.workspace.T), quat_wxyz)

    step = solver.prepare_step(
        reference, measured,
        control_ns=time.monotonic_ns() if control_ns is None else control_ns,
        period_s=period_ns * 1e-9,
    )
    arm_qpos = solver.solve(
        target, step,
        singularity_threshold=solver.ik.action_ee_singularity_threshold,
    )
    return arm_qpos, step
