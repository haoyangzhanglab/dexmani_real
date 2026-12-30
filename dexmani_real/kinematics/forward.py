from collections.abc import Sequence
import numpy as np
from dexmani_real.kinematics import robot_model
from dexmani_real.utils import reject_if, require

def _load_urdf(path):
    # 仅导出关节数据时不需要 Pinocchio。
    import pinocchio as pin

    return pin, pin.buildModelFromUrdf(str(path))

def xhand_joint_indices(model) -> np.ndarray:
    names = robot_model.XHAND_SDK_JOINT_NAMES
    require(
        model.nq == model.nv == model.njoints - 1 == len(names)
        and set(model.names[1:]) == set(names),
        "XHand model mismatch",
    )

    # URDF 遍历顺序可能不同于 SDK，限位也要按相同索引重排。
    indices = np.array([model.joints[model.getJointId(name)].idx_q for name in names], dtype=np.intp)
    limits = np.array([model.lowerPositionLimit, model.upperPositionLimit])[:, indices]
    require(
        np.array_equal(limits, robot_model.RATED_LIMITS["hand"]),
        "loaded XHand model limits differ from SDK limits",
    )
    return indices

class XArm7Kinematics:
    """URDF EEF 与 xArm 固件 EEF 的坐标定义不同。"""

    def __init__(self):
        # 锁定手指，保留实际掌根安装位姿。
        self.pin, robot = _load_urdf(robot_model.XARM7_XHAND_RIGHT_URDF_PATH)
        finger_ids = [i for i, name in enumerate(robot.names) if name in robot_model.XHAND_SDK_JOINT_NAMES]
        self.model = self.pin.buildReducedModel(robot, finger_ids, self.pin.neutral(robot))
        if (
            self.model.nq != robot_model.ARM_DOF
            or tuple(self.model.names[1:]) != robot_model.XARM7_JOINT_NAMES
        ):
            raise ValueError("arm FK active q order must match xArm7 URDF joints")

        self.data = self.model.createData()
        self.eef_frame_id = self.model.getFrameId("custom_eef_link")
        hand_frame_id = self.model.getFrameId("right_hand_link")
        reject_if(max(self.eef_frame_id, hand_frame_id) >= self.model.nframes, "missing arm links")

        self.pin.framesForwardKinematics(self.model, self.data, np.zeros(self.model.nq))
        self.eef_from_handbase = (
            self.data.oMf[self.eef_frame_id].inverse() * self.data.oMf[hand_frame_id]
        ).homogeneous

    def forward(self, qpos: np.ndarray) -> np.ndarray:
        self.pin.forwardKinematics(self.model, self.data, np.asarray(qpos, dtype=np.float64))
        # 取出 T_base_from_eef，避免后续 FK 覆写先前结果。
        return self.pin.updateFramePlacement(self.model, self.data, self.eef_frame_id).homogeneous

    def in_workspace(self, qpos: np.ndarray, bounds_m: np.ndarray) -> bool:
        xyz = self.forward(qpos)[:3, 3]
        return bool(((bounds_m[0] <= xyz) & (xyz <= bounds_m[1])).all())

    def forward_batch(self, qpos: np.ndarray) -> np.ndarray:
        return np.array([self.forward(q) for q in qpos]).reshape(-1, 4, 4)

class XHandKinematics:
    def __init__(self):
        self.pin, self.model = _load_urdf(robot_model.XHAND_RIGHT_URDF_PATH)
        self.sdk_to_urdf = np.argsort(xhand_joint_indices(self.model))
        self.data = self.model.createData()

        # Pinocchio 原地更新 oMf，可复用视图，每次 FK 后再复制到结果数组。
        self.frames = tuple(self.data.oMf)
        self.fingertip_frame_ids = tuple(map(self.frame_id, robot_model.XHAND_FINGERTIP_LINK_NAMES))

    def frame_id(self, name: str) -> int:
        frame_id = self.model.getFrameId(name)
        reject_if(frame_id >= self.model.nframes, f"missing XHand frame {name}")
        return frame_id

    def forward_batch(self, qpos: np.ndarray, frame_ids: Sequence[int]) -> np.ndarray:
        """按 SDK 关节顺序计算各帧的手基座系连杆变换。"""
        frames = [self.frames[i] for i in frame_ids]
        result = np.empty((len(qpos), len(frames), 4, 4))
        for i, q_urdf in enumerate(qpos[:, self.sdk_to_urdf]):
            self.pin.framesForwardKinematics(self.model, self.data, q_urdf)
            result[i] = [frame.homogeneous for frame in frames]
        return result
