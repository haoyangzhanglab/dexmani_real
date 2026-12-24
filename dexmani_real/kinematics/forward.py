"""xArm 基座系的机械臂 FK，以及手基座系的 XHand link FK。"""

from collections.abc import Sequence

import numpy as np

from dexmani_real.kinematics import robot_model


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
        if max(self.eef_frame_id, handbase_id) >= self.model.nframes:
            raise ValueError("arm URDF must include custom_eef_link and right_hand_link")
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
        """一段臂关节轨迹的末端变换，形状 [T, 4, 4]，空轨迹保留矩阵形状。"""
        return np.array([self.forward(q) for q in qpos]).reshape(-1, 4, 4)


class XHandKinematics:
    """XHand 掌系 FK，输入和雅可比列均按 SDK 关节顺序排列。"""

    def __init__(self):
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(robot_model.XHAND_RIGHT_URDF_PATH))
        self.sdk_indices = xhand_joint_indices(self.model)
        self.sdk_to_urdf = np.argsort(self.sdk_indices)
        self.data = self.model.createData()
        # Pinocchio 原地更新 oMf，复用对应视图。每次对外返回独立的 NumPy 数组。
        self.frames = tuple(self.data.oMf)
        self.joint_frame_ids = tuple(self.model.getFrameId(n) for n in robot_model.XHAND_SDK_JOINT_NAMES)
        self.fingertip_frame_ids = tuple(self.model.getFrameId(n) for n in robot_model.XHAND_FINGERTIP_LINK_NAMES)
        if any(fid >= self.model.nframes for fid in self.fingertip_frame_ids):
            raise ValueError("fingertip frame is missing from the hand URDF")
        # 求解器每次迭代只需要指尖。视图随 Pinocchio 原地更新，按需复制位置和旋转。
        self._tip_positions = tuple(self.frames[i].translation for i in self.fingertip_frame_ids)
        self._tip_rotations = tuple(self.frames[i].rotation for i in self.fingertip_frame_ids)
        # 从末关节到指尖的单位向量，表达在各自的指尖系。拇指与四根长指的局部轴不同。
        offsets = [self.model.frames[i].placement for i in self.fingertip_frame_ids]
        axes = np.array([pose.rotation.T @ pose.translation for pose in offsets])
        self.distal_lengths = np.linalg.norm(axes, axis=1)
        if np.any(self.distal_lengths <= 0):
            raise ValueError("XHand fingertip must be offset from its distal joint")
        self.tip_axes = axes / self.distal_lengths[:, None]

    def fingertips(self, qpos: np.ndarray) -> np.ndarray:
        """手基座系中的五个指尖位置，按拇指到小指排列。"""
        self.pin.framesForwardKinematics(self.model, self.data, qpos[self.sdk_to_urdf])
        return np.array(self._tip_positions)

    def fingertip_poses(
        self, qpos: np.ndarray, *, jacobians: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """掌系指尖位置、末节单位方向和可选的空间雅可比 (5, 6, 12)，先平移后旋转。"""
        ids = self.fingertip_frame_ids
        tips = self.fingertips(qpos)
        directions = np.einsum("ijk,ik->ij", np.array(self._tip_rotations), self.tip_axes)
        jac = None
        if jacobians:
            pin = self.pin
            # 省略 q，直接使用上面 FK 已更新的关节位姿。
            pin.computeJointJacobians(self.model, self.data)
            spatial = np.array([pin.getFrameJacobian(self.model, self.data, i, pin.LOCAL_WORLD_ALIGNED) for i in ids])
            jac = spatial[:, :, self.sdk_indices]
        return tips, directions, jac

    def forward(self, qpos: np.ndarray, frame_ids: Sequence[int]) -> np.ndarray:
        """返回选定连杆在手基座系下的齐次变换，关节按 SDK 顺序排列。"""
        self.pin.framesForwardKinematics(self.model, self.data, qpos[self.sdk_to_urdf])
        return np.array([self.frames[i].homogeneous for i in frame_ids])
