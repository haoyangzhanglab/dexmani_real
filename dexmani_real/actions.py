"""统一训练标签和策略输出的动作定义。目标采用绝对关节角，或基座系末端位姿与手指关节角。"""

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal, NamedTuple
import numpy as np
from dexmani_real.geometry.pose import EEF_POSE_DIM, eef_pose_columns
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF

ACTION_SEMANTICS = {
    "arm_action_semantics": "q_goal_first_servo_accepted",
    "hand_action_semantics": "q_goal_sdk_write_acknowledged",
}
OBSERVATION_TIMING = "before_action"
TRAINING_ACTION_SEMANTICS = dict(
    ACTION_SEMANTICS,
    observation_timing=OBSERVATION_TIMING,
    action_semantics="submitted_joint_target",
)

class ActionSpec(NamedTuple):
    mode: str
    dim: int
    geometry: str

ACTION_SPECS = {
    "action": ActionSpec("joint", ARM_DOF + HAND_DOF, "xarm7_rad_xhand_rad"),
    "action_ee": ActionSpec("eef", EEF_POSE_DIM + HAND_DOF, "base_xyz_m_rot6d_xhand_rad"),
}
ActionSource = Literal["teleop", "expert", "policy"]

@dataclass(frozen=True, slots=True)
class ActionRequest:
    """控制器提出的原始动作。限速和 IK 都可能使实际目标与请求不同。"""

    source: ActionSource
    values: np.ndarray
    mapping: str | None = None
    request_slot: int = -1
    action_index: int = -1

    def __post_init__(self):
        # 停机后才写盘，先冻结请求，设备回执仍可补全。
        values = np.array(self.values, copy=True)
        values.flags.writeable = False
        object.__setattr__(self, "values", values)

def action_metadata(name: str) -> dict:
    return dict(ACTION_SEMANTICS, observation_timing=OBSERVATION_TIMING, geometry=ACTION_SPECS[name].geometry)

def encode_actions(targets, fields: Collection[str], *, arm_fk):
    labels = {}
    if "action" in fields:
        labels["action"] = targets.astype(np.float32)

    if "action_ee" in fields:
        base_from_eef = arm_fk.forward_batch(targets[:, :ARM_DOF])
        labels["action_ee"] = np.concatenate(
            (*eef_pose_columns(base_from_eef), targets[:, ARM_DOF:]),
            axis=1,
            dtype=np.float32,
        )
    return labels
