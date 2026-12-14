"""xArm 基座系的机械臂 FK，以及手基座系的 XHand link FK。"""

import xml.etree.ElementTree as ET
from collections.abc import Sequence

import numpy as np

from dexmani_real.robot.model import (
    ARM_DOF,
    HAND_DOF,
    XARM7_JOINT_NAMES,
    XARM7_XHAND_RIGHT_URDF_PATH,
    XHAND_FINGERTIP_LINK_NAMES,
    XHAND_RATED_QPOS_MAX_RAD,
    XHAND_RATED_QPOS_MIN_RAD,
    XHAND_RIGHT_URDF_PATH,
    XHAND_SDK_JOINT_NAMES,
)


def kinematic_urdf(root_link: str, *, stop_link: str | None = None) -> str:
    """从完整组合 URDF 提取运动学子树，保留原始 joint 定义并移除网格。"""
    root = ET.parse(XARM7_XHAND_RIGHT_URDF_PATH).getroot()
    link_names = {link.attrib["name"] for link in root.findall("link")}
    children: dict[str, list[str]] = {}
    joint_parents: dict[str, str] = {}
    for joint in root.findall("joint"):
        name = joint.get("name")
        if not name or name in joint_parents:
            raise ValueError(f"robot URDF contains an empty or duplicate joint name {name!r}")
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or child is None:
            raise ValueError(f"URDF joint {name} must name its parent and child")
        joint_parents[name] = parent.attrib["link"]
        children.setdefault(joint_parents[name], []).append(child.attrib["link"])
    links = set()
    pending = [root_link]
    while pending:
        name = pending.pop()
        if name not in link_names:
            raise ValueError(f"robot URDF is missing link {name}")
        if name in links:
            raise ValueError(f"robot URDF reaches link {name} more than once")
        links.add(name)
        if name != stop_link:
            pending.extend(children.get(name, ()))
    # 保留遍历过的父连杆发出的全部关节，截断连杆只保留自身。
    parents = links - {stop_link}
    for node in list(root):
        if node.tag == "joint" and joint_parents[node.attrib["name"]] not in parents:
            root.remove(node)
        elif node.tag == "link":
            if node.attrib["name"] not in links:
                root.remove(node)
            else:
                for geometry in (*node.findall("visual"), *node.findall("collision")):
                    node.remove(geometry)
    return ET.tostring(root, encoding="unicode")


def _hand_joint_frames(model):
    """用父连杆下的零位和关节自身坐标系的运动轴消去手掌安装位姿。"""
    import pinocchio as pin

    data = model.createData()
    pin.computeJointJacobians(model, data, pin.neutral(model))
    for name in XHAND_SDK_JOINT_NAMES:
        joint = model.getJointId(name)
        parent = model.frames[model.frames[model.getFrameId(name)].previousFrame]
        origin = parent.placement.inverse() * model.jointPlacements[joint]
        axis = pin.getJointJacobian(model, data, joint, pin.LOCAL)[:, model.joints[joint].idx_v]
        yield parent.name, origin, axis


def sdk_q_indices(model, *, with_arm: bool) -> np.ndarray:
    """实际加载的 Pinocchio 模型中，各 SDK 关节在 q 中的位置。"""
    import pinocchio as pin

    names = (*XARM7_JOINT_NAMES, *XHAND_SDK_JOINT_NAMES) if with_arm else XHAND_SDK_JOINT_NAMES
    if model.nq != len(names) or model.nv != len(names) or set(model.names[1:]) != set(names):
        raise ValueError("loaded model joints do not match the SDK joint names and dimensions")
    indices = np.array([model.joints[model.getJointId(name)].idx_q for name in names], dtype=np.intp)
    hand = indices[-HAND_DOF:]
    if not (np.array_equal(model.lowerPositionLimit[hand], XHAND_RATED_QPOS_MIN_RAD)
            and np.array_equal(model.upperPositionLimit[hand], XHAND_RATED_QPOS_MAX_RAD)):
        raise ValueError("loaded XHand model limits differ from rated SDK limits")
    # FK 和碰撞都来自组合模型，独立手模型才可发现两者共有的轴向或安装错误。
    reference = pin.buildModelFromUrdf(str(XHAND_RIGHT_URDF_PATH))
    if set(reference.names[1:]) != set(XHAND_SDK_JOINT_NAMES):
        raise ValueError("standalone XHand URDF joints do not match the SDK")
    for name, (parent, origin, axis), (ref_parent, ref_origin, ref_axis) in zip(
        XHAND_SDK_JOINT_NAMES, _hand_joint_frames(model), _hand_joint_frames(reference), strict=True,
    ):
        if (parent != ref_parent or not origin.isApprox(ref_origin, 1e-9)
                or not np.allclose(axis, ref_axis, rtol=0, atol=1e-9)):
            raise ValueError(f"{name}: joint frame or motion axis differs from standalone XHand URDF")
    return indices


class ArmFK:
    """URDF EEF 与 xArm 固件 EEF 的坐标定义不同。"""

    def __init__(self):
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromXML(kinematic_urdf("link_base", stop_link="right_hand_link"))
        active = tuple(self.model.names[1:])
        if self.model.nq != ARM_DOF or active != XARM7_JOINT_NAMES:
            raise ValueError("arm FK active q order must match xArm7 URDF joints")
        self.data = self.model.createData()
        self.eef_frame_id = self.model.getFrameId("custom_eef_link")
        handbase_id = self.model.getFrameId("right_hand_link")
        if max(self.eef_frame_id, handbase_id) >= self.model.nframes:
            raise ValueError("arm URDF must include custom_eef_link and right_hand_link")
        pin.forwardKinematics(self.model, self.data, np.zeros(self.model.nq))
        eef = pin.updateFramePlacement(self.model, self.data, self.eef_frame_id)
        handbase = pin.updateFramePlacement(self.model, self.data, handbase_id)
        self.eef_from_handbase = (eef.inverse() * handbase).homogeneous.copy()

    def forward(self, qpos: np.ndarray) -> np.ndarray:
        """返回独立的基座系 EEF SE(3)，后续 FK 不会覆写它。"""
        self.pin.forwardKinematics(self.model, self.data, np.asarray(qpos, dtype=np.float64))
        pose = self.pin.updateFramePlacement(self.model, self.data, self.eef_frame_id)
        return pose.homogeneous.copy()


class HandFK:
    """从组合 URDF 提取手部子树，输入关节及雅可比列均按 SDK 顺序。"""

    def __init__(self):
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromXML(kinematic_urdf("right_hand_link"))
        # FK 输入从 SDK 顺序转到模型顺序，雅可比列做反向排列。
        self.sdk_q_indices = sdk_q_indices(self.model, with_arm=False)
        self.sdk_to_urdf = np.argsort(self.sdk_q_indices)
        self.data = self.model.createData()
        self.fingertip_frame_ids = tuple(self.model.getFrameId(n) for n in XHAND_FINGERTIP_LINK_NAMES)
        if any(fid >= self.model.nframes for fid in self.fingertip_frame_ids):
            raise ValueError("fingertip frame is missing from the hand URDF")

    def neutral_joint_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 SDK 顺序的中立轴心与手基座系转轴。"""
        self.pin.computeJointJacobians(self.model, self.data, np.zeros(self.model.nq))
        origins, axes = [], []
        for name in XHAND_SDK_JOINT_NAMES:
            jid = self.model.getJointId(name)
            joint = self.model.joints[jid]
            origins.append(self.data.oMi[jid].translation.copy())
            jac = self.pin.getJointJacobian(
                self.model, self.data, jid, self.pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
            )
            axes.append(jac[3:, joint.idx_v].copy())
        return np.array(origins), np.array(axes)

    def positions(
        self, qpos: np.ndarray, frame_ids: Sequence[int], *, with_jacobians: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """手基座系下的点位置和可选位置雅可比。所有指节共用一次运动学计算。"""
        pin, model, data = self.pin, self.model, self.data
        q = qpos[self.sdk_to_urdf]
        if with_jacobians:
            pin.computeJointJacobians(model, data, q)
        else:
            pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        placements = data.oMf
        points = np.array([placements[i].translation for i in frame_ids])
        if not with_jacobians:
            return points, None
        jacobians = np.array([
            pin.getFrameJacobian(model, data, i, pin.LOCAL_WORLD_ALIGNED)[:3] for i in frame_ids
        ])
        return points, jacobians[..., self.sdk_q_indices]

    def forward(
        self, qpos: np.ndarray, frame_ids: Sequence[int], *, out: np.ndarray | None = None,
    ) -> np.ndarray:
        """输入已在反馈、Raw 批次或重定向求解入口检查，按 SDK 顺序排列。"""
        q = qpos[self.sdk_to_urdf]
        self.pin.forwardKinematics(self.model, self.data, q)
        if out is None:
            out = np.empty((len(frame_ids), 4, 4))
        for index, fid in enumerate(frame_ids):
            out[index] = self.pin.updateFramePlacement(self.model, self.data, fid).homogeneous
        return out


def eef_poses(arm_qpos: np.ndarray, *, arm_fk: ArmFK) -> np.ndarray:
    """用调用方拥有的 FK 返回 float64[T,4,4] 基座系 EEF 变换。"""
    poses = np.empty((len(arm_qpos), 4, 4), dtype=np.float64)
    for index, qpos in enumerate(arm_qpos):
        poses[index] = arm_fk.forward(qpos)
    return poses
