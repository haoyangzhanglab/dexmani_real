"""VR 接收启动和相邻腕包检查，供遥操作和人工干预共用。"""

import logging
from math import acos, degrees
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

VR_RECOVERY_SAMPLES = 3
VRUpdate = Literal["fresh", "jump"]


class VRMotionTracker:
    """腕包和关键点独立到达。联合控制只在两路都推进后消费一个新样本。"""

    def __init__(self, teleoperator):
        self.config = teleoperator.config
        self.period_ns = teleoperator.period_ns
        self.hand_enabled = teleoperator.hand_retargeter is not None
        self.reset()

    def reset(self):
        self._previous: dict | None = None

    def update(self, row) -> VRUpdate | None:
        """首帧只建基准。用包身份和接收时间判定更新，坐标只用于检查运动。"""
        previous = self._previous
        vr = row.vr
        control_ns = row.control_timestamp_ns
        if previous is None:
            self._previous = vr
            self.wrist_control_ns = control_ns
            return None
        # 同批包可以增加序号，但不能用同一个来源时刻续租。
        if (
            vr["wrist_sequence_id"] <= previous["wrist_sequence_id"]
            or vr["wrist_recv_ts_ns"] <= previous["wrist_recv_ts_ns"]
        ):
            return None

        jumped = self._wrist_pose_jumped(previous, row)
        # 手部停更时仍立即响应腕姿跳变。普通半帧不消耗较快一路的更新。
        if (
            self.hand_enabled
            and not jumped
            and (
                vr["landmarks_sequence_id"] <= previous["landmarks_sequence_id"]
                or vr["landmarks_recv_ts_ns"] <= previous["landmarks_recv_ts_ns"]
            )
        ):
            return None
        self._previous = vr
        self.wrist_control_ns = control_ns
        return "jump" if jumped else "fresh"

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
