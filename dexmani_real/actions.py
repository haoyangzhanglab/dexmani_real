"""训练与部署共用绝对目标。手部始终用关节角，机械臂用关节角或基座系末端位姿。"""

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal, NamedTuple
import numpy as np
from dexmani_real.geometry.pose import EEF_POSE_DIM, eef_pose_columns
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF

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
