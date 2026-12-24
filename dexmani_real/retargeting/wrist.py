from dataclasses import dataclass
from math import acos, degrees, expm1, pi, radians

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.geometry.pose import WXYZ_TO_XYZW, XYZW_TO_WXYZ, Pose
from dexmani_real.utils import reject_if, require


class StartPoseRejected(ValueError):
    """实测起点无法建立 VR 映射。"""


class WristTrackingLost(RuntimeError):
    """腕姿映射或关节跟踪触发保护，需制动并重新对齐。"""


def wrist_delta(previous, vr):
    displacement = np.linalg.norm(vr["wrist_pos"] - previous["wrist_pos"])
    dot = abs(vr["wrist_quat_wxyz"] @ previous["wrist_quat_wxyz"])
    return displacement, degrees(2 * acos(min(dot, 1.0)))


@dataclass(frozen=True, slots=True)
class WristMapping:
    source_ns: int
    wrist_origin: np.ndarray
    robot_origin: np.ndarray
    rotation_offset: Rotation
    filtered: Pose


def map_wrist(previous, vr, command: Pose, calibration: Rotation, workspace, config) -> WristMapping:
    stamp, pos = vr["wrist_recv_ts_ns"], np.asarray(vr["wrist_pos"], dtype=float)
    require(np.isfinite(pos).all(), "invalid wrist position")
    rot = calibration * Rotation.from_quat(vr["wrist_quat_wxyz"][WXYZ_TO_XYZW])
    current = Rotation.from_quat(command.q[WXYZ_TO_XYZW])
    lo, hi = workspace.T
    if previous is None:
        outside = (command.p < lo - 1e-9) | (command.p > hi + 1e-9)
        reject_if(outside.any(), "实测末端超出允许的起点范围", StartPoseRejected)
        # R_target = C R_wrist R_start⁻¹ C⁻¹ R_robot。右侧常量在建锚时固定。
        return WristMapping(stamp, pos.copy(), command.p.copy(), rot.inv() * current, command)
    dt = (stamp - previous.source_ns) * 1e-9
    reject_if(dt <= 0, "wrist sample time must advance")
    last = previous.filtered
    lo, hi = np.minimum(lo, last.p), np.maximum(hi, last.p)
    displacement = config.vr_pos_scale * calibration.apply(pos - previous.wrist_origin)
    desired = np.clip(previous.robot_origin + displacement, lo, hi)
    last_rot = Rotation.from_quat(last.q[WXYZ_TO_XYZW])
    dr = (last_rot.inv() * rot * previous.rotation_offset).as_rotvec()

    def smooth(error, beta):
        hz = config.wrist_min_cutoff_hz + beta * np.linalg.norm(error)
        return -expm1(-2 * pi * hz * dt) * error

    p = last.p + smooth(desired - last.p, config.wrist_position_beta_hz_per_m)
    r = last_rot * Rotation.from_rotvec(smooth(dr, config.wrist_rotation_beta_hz_per_rad))
    reject_if(np.linalg.norm(p - command.p) > config.max_position_lead_m, "末端位置跟随偏差过大", WristTrackingLost)
    angle = (current.inv() * r).magnitude()
    reject_if(angle > radians(config.max_rotation_lead_deg), "末端旋转跟随偏差过大", WristTrackingLost)
    filtered = Pose(np.clip(p, lo, hi), r.as_quat()[XYZW_TO_WXYZ])
    # 在工作区边缘释放位移积压。回撤时立即生效。
    return WristMapping(stamp, pos.copy(), desired, previous.rotation_offset, filtered)
