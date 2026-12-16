"""VR 接收启动和相邻腕包检查，供遥操作和人工干预共用。"""

import logging
from math import acos, degrees
from typing import NamedTuple

import numpy as np

logger = logging.getLogger(__name__)

VR_RECOVERY_SAMPLES = 3


class VRUpdate(NamedTuple):
    new_wrist: bool
    new_landmarks: bool
    jumped: bool = False
    advances_recovery: bool = False


class VRMotionTracker:
    """仅比较连续的 VR 观测。腕包和关键点独立更新，腕部限速沿用上次新腕包的控制时刻。"""

    def __init__(self, teleoperator):
        self.config = teleoperator.config
        self.period_ns = teleoperator.period_ns
        self.hand_enabled = teleoperator.hand_retargeter is not None
        self.reset()

    def reset(self):
        self._previous: dict | None = None

    def update(self, row) -> VRUpdate | None:
        """首帧只建基准。同一来源不续租，数值重复的新包不计入恢复窗口。"""
        previous = self._previous
        vr = row.vr
        control_ns = row.control_timestamp_ns
        if previous is None:
            self._previous = vr
            self.wrist_control_ns = control_ns
            return None
        # 两个来源都没推进时不续租。保留上次基准，下一拍仍需检查腕姿跳变。
        if vr["wrist_recv_ts_ns"] <= previous["wrist_recv_ts_ns"] and (
            not self.hand_enabled or vr["landmarks_recv_ts_ns"] <= previous["landmarks_recv_ts_ns"]
        ):
            return None

        self._previous = vr
        new_wrist = vr["wrist_sequence_id"] != previous["wrist_sequence_id"]
        new_landmarks = self.hand_enabled and vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]
        if not new_wrist:
            return VRUpdate(False, new_landmarks)

        q, prev_q = vr["wrist_quat_wxyz"], previous["wrist_quat_wxyz"]
        same_wrist = np.array_equal(vr["wrist_pos"], previous["wrist_pos"]) and (
            np.array_equal(q, prev_q) or np.array_equal(q, -prev_q)
        )
        jumped = not same_wrist and self._wrist_pose_jumped(previous, row)
        self.wrist_control_ns = control_ns
        changed = not same_wrist or (new_landmarks and not np.array_equal(vr["landmarks"], previous["landmarks"]))
        return VRUpdate(True, new_landmarks, jumped=jumped, advances_recovery=changed and not jumped)

    def _wrist_pose_jumped(self, previous, row) -> bool:
        vr = row.vr
        control_interval_ns = row.control_timestamp_ns - self.wrist_control_ns
        wrist_interval_ns = int(vr["wrist_recv_ts_ns"]) - int(previous["wrist_recv_ts_ns"])
        # TCP 可成批到包，两次新腕包的控制间隔和接收间隔共用同一单步上限。
        budget_s = min(max(control_interval_ns, wrist_interval_ns), 1.5 * self.period_ns) / 1e9
        displacement_m = float(np.linalg.norm(vr["wrist_pos"] - previous["wrist_pos"]))
        dot = abs(float(np.dot(vr["wrist_quat_wxyz"], previous["wrist_quat_wxyz"])))
        rotation_deg = degrees(2.0 * acos(min(dot, 1.0)))
        if (
            displacement_m <= self.config.vr_max_wrist_speed_m_s * budget_s
            and rotation_deg <= self.config.vr_max_wrist_angular_speed_deg_s * budget_s
        ):
            return False
        logger.warning("VR 腕姿突变，暂停跟随。位移 %.1f mm，转角 %.1f°", displacement_m * 1e3, rotation_deg)
        return True


def start_vr(sensors, teleoperator, vr_config) -> None:
    """示教与接管共用 VR 启动。控制端按连接代次和来源时间检查每帧。"""
    from dexmani_real.devices.vr.streamer import run_vr

    sensors.start("vr", run_vr, vr_config, hand_enabled=teleoperator.hand_retargeter is not None)
