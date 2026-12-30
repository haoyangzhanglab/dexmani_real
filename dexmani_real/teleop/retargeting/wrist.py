from math import acos, degrees, expm1, pi, radians
from typing import NamedTuple
import numpy as np
from scipy.spatial.transform import Rotation
from dexmani_real.geometry.pose import Pose
from dexmani_real.utils import reject_if

class StartPoseRejected(ValueError):
    """实测起点无法建立 VR 映射。"""

class WristTrackingLost(RuntimeError):
    """映射的腕姿超出末端跟随范围，需制动并重新对齐。"""

def wrist_delta(previous, vr):
    distance_m = np.linalg.norm(vr["wrist_pos"] - previous["wrist_pos"])
    # q 与 -q 表示同一腕姿，取绝对值避免符号翻转被误判为跳变。
    cos_half_angle = abs(vr["wrist_quat_wxyz"] @ previous["wrist_quat_wxyz"])
    return distance_m, degrees(2 * acos(min(cos_half_angle, 1.0)))

class WristMapping(NamedTuple):
    source_ns: int
    wrist_origin: np.ndarray
    robot_origin: np.ndarray
    rotation_offset: Rotation
    filtered: Pose

def map_wrist(previous, vr, command: Pose, calibration: Rotation, workspace, config) -> WristMapping:
    stamp_ns, wrist_pos = vr["wrist_recv_ts_ns"], vr["wrist_pos"]
    wrist_rot = calibration * Rotation.from_quat(vr["wrist_quat_wxyz"], scalar_first=True)
    command_rot = Rotation.from_quat(command.q, scalar_first=True)
    lo, hi = workspace.T

    if previous is None:
        reject_if(
            ((command.p < lo - 1e-9) | (command.p > hi + 1e-9)).any(),
            "实测末端超出允许的起点范围", StartPoseRejected,
        )
        # 在基座系固定初始偏移 R_wrist⁻¹ R_robot，建锚时无需对齐绝对姿态。
        return WristMapping(stamp_ns, wrist_pos, command.p.copy(), wrist_rot.inv() * command_rot, command)

    dt_s = (stamp_ns - previous.source_ns) * 1e-9
    last = previous.filtered

    # 建锚可在内缩范围外，退回边界前不能把原位保持变成移动。
    lo, hi = np.minimum(lo, last.p), np.maximum(hi, last.p)
    delta_p = config.vr_pos_scale * calibration.apply(wrist_pos - previous.wrist_origin)
    target_p = np.clip(previous.robot_origin + delta_p, lo, hi)

    last_rot = Rotation.from_quat(last.q, scalar_first=True)
    delta_rotvec = (last_rot.inv() * wrist_rot * previous.rotation_offset).as_rotvec()

    def smooth(error, beta):
        cutoff_hz = config.wrist_min_cutoff_hz + beta * np.linalg.norm(error)
        return -expm1(-2 * pi * cutoff_hz * dt_s) * error

    p = last.p + smooth(target_p - last.p, config.wrist_position_beta_hz_per_m)
    rot = last_rot * Rotation.from_rotvec(smooth(delta_rotvec, config.wrist_rotation_beta_hz_per_rad))

    reject_if(
        np.linalg.norm(p - command.p) > config.max_position_lead_m,
        "末端位置跟随偏差过大", WristTrackingLost,
    )
    lead_rad = (command_rot.inv() * rot).magnitude()
    reject_if(lead_rad > radians(config.max_rotation_lead_deg), "末端旋转跟随偏差过大", WristTrackingLost)

    # 用裁剪后的目标更新下一帧的平移起点，触边后回撤立即生效。
    filtered = Pose(np.clip(p, lo, hi), rot.as_quat(scalar_first=True))
    return WristMapping(stamp_ns, wrist_pos, target_p, previous.rotation_offset, filtered)
