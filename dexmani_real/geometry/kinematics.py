"""xArm 基座系的机械臂 FK，以及手基座系的 XHand link FK。"""

from collections.abc import Sequence

import numpy as np

from dexmani_real.geometry import robot_model


def _hand_joint_frames(model, links):
    """逐连杆比较父节点下的零位和运动轴，包括决定指尖位置的固定关节。"""
    import pinocchio as pin

    data = model.createData()
    pin.computeJointJacobians(model, data, pin.neutral(model))
    for name in links:
        body = model.getFrameId(name, pin.BODY)
        if body >= model.nframes:
            raise ValueError(f"missing XHand link: {name}")
        joint = model.frames[model.frames[body].previousFrame]
        parent = model.frames[joint.previousFrame]
        if joint.type == pin.JOINT:
            idx = joint.parent
            placement = model.jointPlacements[idx]
            axis = pin.getJointJacobian(model, data, idx, pin.LOCAL)[:, model.joints[idx].idx_v]
        else:
            placement, axis = joint.placement, np.zeros(6)
        yield (parent.name, joint.name), parent.placement.inverse() * placement, axis


def _sdk_q_indices(model, names) -> np.ndarray:
    """实际加载的 Pinocchio 模型中，各 SDK 关节在 q 中的位置。"""
    if model.nq != len(names) or model.nv != len(names) or set(model.names[1:]) != set(names):
        raise ValueError("loaded model joints do not match the SDK joint names and dimensions")
    indices = np.array([model.joints[model.getJointId(name)].idx_q for name in names], dtype=np.intp)
    hand = indices[-robot_model.HAND_DOF :]
    if not (
        np.array_equal(model.lowerPositionLimit[hand], robot_model.XHAND_RATED_QPOS_MIN_RAD)
        and np.array_equal(model.upperPositionLimit[hand], robot_model.XHAND_RATED_QPOS_MAX_RAD)
    ):
        raise ValueError("loaded XHand model limits differ from rated SDK limits")
    return indices


def load_xhand_model(*, with_arm: bool):
    """重定向用独立手模型，碰撞用组合模型。核对 SDK 顺序、关节轴和安装位置。"""
    import pinocchio as pin

    robot = pin.buildModelFromUrdf(str(robot_model.XARM7_XHAND_RIGHT_URDF_PATH))
    hand = pin.buildModelFromUrdf(str(robot_model.XHAND_RIGHT_URDF_PATH))
    robot_indices = _sdk_q_indices(robot, robot_model.XARM7_JOINT_NAMES + robot_model.XHAND_SDK_JOINT_NAMES)
    hand_indices = _sdk_q_indices(hand, robot_model.XHAND_SDK_JOINT_NAMES)
    links = [f.name for f in hand.frames if f.type == pin.BODY and f.name != "right_hand_link"]
    for name, (parent, origin, axis), (ref_parent, ref_origin, ref_axis) in zip(
        links, _hand_joint_frames(robot, links), _hand_joint_frames(hand, links), strict=True
    ):
        if (
            parent != ref_parent
            or not origin.isApprox(ref_origin, 1e-9)
            or not np.allclose(axis, ref_axis, rtol=0, atol=1e-9)
        ):
            raise ValueError(f"{name}: joint frame or motion axis differs from standalone XHand URDF")
    return (robot, robot_indices) if with_arm else (hand, hand_indices)


class ArmFK:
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


class HandFK:
    """独立 XHand 模型的关节输入和雅可比列均按 SDK 顺序。"""

    def __init__(self):
        import pinocchio as pin

        self.pin = pin
        self.model, self.sdk_q_indices = load_xhand_model(with_arm=False)
        # FK 输入从 SDK 顺序转到模型顺序，雅可比列做反向排列。
        self.sdk_to_urdf = np.argsort(self.sdk_q_indices)
        self.data = self.model.createData()
        # Pinocchio 原地更新 oMf，复用对应视图。每次对外返回独立的 NumPy 数组。
        self.frames = tuple(self.data.oMf)
        self.translations = tuple(frame.translation for frame in self.frames)
        self.fingertip_frame_ids = tuple(self.model.getFrameId(n) for n in robot_model.XHAND_FINGERTIP_LINK_NAMES)
        if any(fid >= self.model.nframes for fid in self.fingertip_frame_ids):
            raise ValueError("fingertip frame is missing from the hand URDF")

    def neutral_joint_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 SDK 顺序的中立轴心与手基座系转轴。"""
        # 单自由度转动关节的世界系转轴就是整手雅可比的角速度列。
        jacobian = self.pin.computeJointJacobians(self.model, self.data, np.zeros(self.model.nq))
        origins = [self.data.oMi[self.model.getJointId(name)].translation for name in robot_model.XHAND_SDK_JOINT_NAMES]
        return np.array(origins), jacobian[3:, self.sdk_q_indices].T

    def positions(
        self, qpos: np.ndarray, frame_ids: Sequence[int], *, with_jacobians: bool = False
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """手基座系下的点位置和可选位置雅可比。所有指节共用一次运动学计算。"""
        pin, model, data = self.pin, self.model, self.data
        q = qpos[self.sdk_to_urdf]
        if with_jacobians:
            pin.computeJointJacobians(model, data, q)
            pin.updateFramePlacements(model, data)
        else:
            pin.framesForwardKinematics(model, data, q)
        points = np.array([self.translations[i] for i in frame_ids])
        if not with_jacobians:
            return points, None
        jacobians = np.array([pin.getFrameJacobian(model, data, i, pin.LOCAL_WORLD_ALIGNED)[:3] for i in frame_ids])
        return points, jacobians[..., self.sdk_q_indices]

    def forward(self, qpos: np.ndarray, frame_ids: Sequence[int]) -> np.ndarray:
        """返回选定连杆在手基座系下的齐次变换，关节按 SDK 顺序排列。"""
        self.pin.framesForwardKinematics(self.model, self.data, qpos[self.sdk_to_urdf])
        return np.array([self.frames[i].homogeneous for i in frame_ids])


def eef_poses(arm_qpos: np.ndarray, *, arm_fk: ArmFK) -> np.ndarray:
    """用调用方拥有的 FK 返回 float64[T,4,4] 基座系 EEF 变换。"""
    poses = np.empty((len(arm_qpos), 4, 4), dtype=np.float64)
    for index, qpos in enumerate(arm_qpos):
        poses[index] = arm_fk.forward(qpos)
    return poses
