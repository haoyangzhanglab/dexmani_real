"""基座系下的相对腕姿映射。只有完整提交的目标才进入下一拍的滤波历史。"""

from dataclasses import dataclass
from math import acos, degrees, exp, expm1, pi, radians, sqrt

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.configs.control.teleop import TeleopConfig
from dexmani_real.geometry.pose import WXYZ_TO_XYZW, XYZW_TO_WXYZ, Pose


class StartPoseRejected(ValueError):
    """实测起点无法建立 VR 映射。"""


class WristTrackingLost(RuntimeError):
    """腕姿映射或关节跟踪触发保护，需制动并重新对齐。"""


def wrist_delta(previous: dict, vr: dict) -> tuple[float, float]:
    """接收端已归一化四元数。按最短转角比较，忽略符号翻转。"""
    displacement = float(np.linalg.norm(vr["wrist_pos"] - previous["wrist_pos"]))
    dot = abs(float(np.dot(vr["wrist_quat_wxyz"], previous["wrist_quat_wxyz"])))
    return displacement, degrees(2.0 * acos(min(dot, 1.0)))


def _position_step(error: np.ndarray, dt: float, cutoff: float, beta: float) -> np.ndarray:
    """精确积分 f = max(f_min, β|e|)。进入小误差区后只做固定低通，保留微动。"""
    elapsed = 2 * pi * cutoff * dt
    ratio = beta * sqrt(error @ error) / cutoff
    if ratio <= 1:
        return -expm1(-elapsed) * error
    # 大误差阶段 1/|e| 线性增加。一拍内穿过分界点时，剩余时间按指数衰减。
    remaining = elapsed - (1 - 1 / ratio)
    if remaining > 0:
        return (1 - exp(-remaining) / ratio) * error
    return (1 - 1 / (1 + elapsed * ratio)) * error


def _rotation_step(error: np.ndarray, dt: float, cutoff: float, beta: float) -> np.ndarray:
    """沿最短旋转向量精确积分 f = f_min + β|e|。"""
    base = -expm1(-2 * pi * cutoff * dt)
    boost = beta * sqrt(error @ error)
    gain = base * (cutoff + boost) / (cutoff + base * boost)
    return gain * error


@dataclass(frozen=True, slots=True)
class WristMapping:
    source_ns: int
    translation_offset: np.ndarray
    rotation_offset: Rotation
    filtered: Pose


def map_wrist(
    previous: WristMapping | None,
    vr: dict,
    command: Pose,
    calibration: Rotation,
    workspace: np.ndarray,
    config: TeleopConfig,
) -> WristMapping:
    stamp = vr["wrist_recv_ts_ns"]
    pos = config.vr_pos_scale * calibration.apply(vr["wrist_pos"])
    if not np.isfinite(pos).all():
        raise ValueError("VR mapped position must be finite")
    rot = calibration * Rotation.from_quat(vr["wrist_quat_wxyz"][WXYZ_TO_XYZW])
    current = Rotation.from_quat(command.q[WXYZ_TO_XYZW])
    lo, hi = workspace.T
    if previous is None:
        if (command.p < lo - 1e-9).any() or (command.p > hi + 1e-9).any():
            raise StartPoseRejected("实测末端超出允许的起点范围，请手动就位或调整范围后重试")
        return WristMapping(stamp, command.p - pos, rot.inv() * current, command)

    dt = (stamp - previous.source_ns) * 1e-9
    if dt <= 0:
        raise ValueError("wrist sample time must advance")
    # 贴边锚定后可以保持或退回，单纯转腕不会把原地目标拉到内缩边界。
    last = previous.filtered
    lo, hi = np.minimum(lo, last.p), np.maximum(hi, last.p)
    desired = np.clip(pos + previous.translation_offset, lo, hi)
    desired_rot = rot * previous.rotation_offset
    last_rot = Rotation.from_quat(last.q[WXYZ_TO_XYZW])
    cutoff = config.wrist_min_cutoff_hz
    p = last.p + _position_step(desired - last.p, dt, cutoff, config.wrist_position_beta_hz_per_m)
    dr = (last_rot.inv() * desired_rot).as_rotvec()
    r = last_rot * Rotation.from_rotvec(_rotation_step(dr, dt, cutoff, config.wrist_rotation_beta_hz_per_rad))

    # 此处限制映射目标相对已提交目标的积压。关节反馈偏差仍由 IK 独立检查。
    if np.linalg.norm(p - command.p) > config.max_position_lead_m:
        raise WristTrackingLost("末端位置跟随偏差过大")
    if (current.inv() * r).magnitude() > radians(config.max_rotation_lead_deg):
        raise WristTrackingLost("末端旋转跟随偏差过大")
    filtered = Pose(np.clip(p, lo, hi), r.as_quat()[XYZW_TO_WXYZ])
    return WristMapping(stamp, desired - pos, previous.rotation_offset, filtered)
