from collections.abc import Sequence

import numpy as np

from dexmani_real.kinematics import robot_model
from dexmani_real.utils import reject_if


def xhand_joint_indices(model) -> np.ndarray:
    """将独立手模型的标量关节映射到 SDK 顺序，并核对手部额定限位。"""
    names = robot_model.XHAND_SDK_JOINT_NAMES
    if not (model.nq == model.nv == model.njoints - 1 == len(names) and set(model.names[1:]) == set(names)):
        raise ValueError("loaded model joints do not match the SDK joint names and dimensions")
    indices = np.array([model.joints[model.getJointId(name)].idx_q for name in names], dtype=np.intp)
    if not (
        np.array_equal(model.lowerPositionLimit[indices], robot_model.XHAND_RATED_QPOS_MIN_RAD)
        and np.array_equal(model.upperPositionLimit[indices], robot_model.XHAND_RATED_QPOS_MAX_RAD)
    ):
        raise ValueError("loaded XHand model limits differ from rated SDK limits")
    return indices


class XArm7Kinematics:
    """URDF EEF 与 xArm 固件 EEF 的坐标定义不同。"""

    def __init__(self):
        import pinocchio as pin

        self.pin = pin
        # 锁定全部手指关节，保留组合模型中真实的掌根安装位姿。
        robot = pin.buildModelFromUrdf(str(robot_model.XARM7_XHAND_RIGHT_URDF_PATH))
        fingers = [i for i, name in enumerate(robot.names) if name in robot_model.XHAND_SDK_JOINT_NAMES]
        self.model = pin.buildReducedModel(robot, fingers, pin.neutral(robot))
        active = tuple(self.model.names[1:])
        if self.model.nq != robot_model.ARM_DOF or active != robot_model.XARM7_JOINT_NAMES:
            raise ValueError("arm FK active q order must match xArm7 URDF joints")
        self.data = self.model.createData()
        self.eef_frame_id = self.model.getFrameId("custom_eef_link")
        handbase_id = self.model.getFrameId("right_hand_link")
        reject_if(max(self.eef_frame_id, handbase_id) >= self.model.nframes, "missing arm links")
        pin.forwardKinematics(self.model, self.data, np.zeros(self.model.nq))
        eef = pin.updateFramePlacement(self.model, self.data, self.eef_frame_id)
        handbase = pin.updateFramePlacement(self.model, self.data, handbase_id)
        self.eef_from_handbase = (eef.inverse() * handbase).homogeneous

    def forward(self, qpos: np.ndarray) -> np.ndarray:
        """返回独立的基座系 EEF SE(3)，后续 FK 不会覆写它。"""
        self.pin.forwardKinematics(self.model, self.data, np.asarray(qpos, dtype=np.float64))
        pose = self.pin.updateFramePlacement(self.model, self.data, self.eef_frame_id)
        return pose.homogeneous

    def forward_batch(self, qpos: np.ndarray) -> np.ndarray:
        return np.array([self.forward(q) for q in qpos]).reshape(-1, 4, 4)


class XHandKinematics:
    def __init__(self):
        import pinocchio as pin

        self.pin, self.model = pin, pin.buildModelFromUrdf(str(robot_model.XHAND_RIGHT_URDF_PATH))
        self.sdk_to_urdf = np.argsort(xhand_joint_indices(self.model))
        self.data = self.model.createData()
        # Pinocchio 原地更新 oMf，复用对应视图。每次对外返回独立的 NumPy 数组。
        self.frames = tuple(self.data.oMf)
        self.fingertip_frame_ids = tuple(self.model.getFrameId(n) for n in robot_model.XHAND_FINGERTIP_LINK_NAMES)
        reject_if(any(fid >= self.model.nframes for fid in self.fingertip_frame_ids), "missing fingertip frame")

    def forward_batch(self, qpos: np.ndarray, frame_ids: Sequence[int]) -> np.ndarray:
        """按 SDK 关节顺序计算各帧的手基座系连杆变换。"""
        frames = [self.frames[i] for i in frame_ids]
        result = np.empty((len(qpos), len(frames), 4, 4))
        for i, q in enumerate(qpos[:, self.sdk_to_urdf]):
            self.pin.framesForwardKinematics(self.model, self.data, q)
            result[i] = [frame.homogeneous for frame in frames]
        return result
