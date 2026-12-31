from math import acos, degrees, radians
from typing import TYPE_CHECKING, NamedTuple
import numpy as np
from dexmani_real.configs.real import TeleopConfig
from dexmani_real.geometry.pose import Pose
from dexmani_real.teleop.retargeting import smoothing_gain
from dexmani_real.utils import reject_if

if TYPE_CHECKING:
    from pinocchio import Quaternion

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
    """位置偏移在基座系相加，旋转偏移在腕部局部系右乘。"""

    source_ns: int
    position_offset: np.ndarray
    rotation_offset: "Quaternion"
    filtered: Pose

def map_wrist(
    previous: WristMapping | None,
    vr: dict,
    command: Pose,
    calibration: "Quaternion",
    workspace: np.ndarray,
    config: TeleopConfig,
) -> WristMapping:
    # 纯关节策略也会导入本模块中的异常类型。
    from pinocchio import Quaternion

    stamp_ns = vr["wrist_recv_ts_ns"]
    wrist_p = config.vr_pos_scale * (calibration * vr["wrist_pos"])
    wrist_rot = calibration * Quaternion(*vr["wrist_quat_wxyz"])
    command_rot = Quaternion(*command.q)
    lo, hi = workspace.T

    if previous is None:
        reject_if(
            ((command.p < lo - 1e-9) | (command.p > hi + 1e-9)).any(),
            "实测末端超出允许的起点范围", StartPoseRejected,
        )
        return WristMapping(
            stamp_ns,
            command.p - wrist_p,
            wrist_rot.inverse() * command_rot,
            command,
        )

    dt_s = (stamp_ns - previous.source_ns) * 1e-9
    last_pose = previous.filtered

    # 起点可能在内缩边界外，保持静止时不能把末端拉回边界。
    lo, hi = np.minimum(lo, last_pose.p), np.maximum(hi, last_pose.p)
    raw_p = wrist_p + previous.position_offset
    target_p = np.clip(raw_p, lo, hi)

    # 吸收越界位移，手腕回撤时末端可立即跟随。
    offset_m = previous.position_offset + (target_p - raw_p)
    dp = target_p - last_pose.p
    cutoff_hz = config.wrist_min_cutoff_hz
    alpha_p = smoothing_gain(np.linalg.norm(dp), dt_s, cutoff_hz, config.wrist_position_beta_hz_per_m)
    filtered_p = last_pose.p + alpha_p * dp

    last_rot = Quaternion(*last_pose.q)
    target_rot = wrist_rot * previous.rotation_offset
    angle_rad = last_rot.angularDistance(target_rot)
    alpha_r = smoothing_gain(angle_rad, dt_s, cutoff_hz, config.wrist_rotation_beta_hz_per_rad)
    filtered_rot = last_rot.slerp(alpha_r, target_rot)

    # 相对已提交目标限制超前量，避免 IK 滞后时继续积累位姿误差。
    lead_m = np.linalg.norm(filtered_p - command.p)
    lead_rad = command_rot.angularDistance(filtered_rot)
    reject_if(lead_m > config.max_position_lead_m, "末端位置跟随偏差过大", WristTrackingLost)
    reject_if(lead_rad > radians(config.max_rotation_lead_deg), "末端旋转跟随偏差过大", WristTrackingLost)

    filtered = Pose(np.clip(filtered_p, lo, hi), filtered_rot.coeffs()[[3, 0, 1, 2]])
    return WristMapping(stamp_ns, offset_m, previous.rotation_offset, filtered)
