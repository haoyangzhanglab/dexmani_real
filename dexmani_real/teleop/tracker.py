"""示教和接管共用的腕姿连续性与手形配对检查。"""

import logging
from math import acos, degrees
from typing import Literal

import numpy as np

from dexmani_real.geometry.robot_model import HandTargetRejected
from dexmani_real.teleop.retargeting.landmarks import HandShape, hand_shape

logger = logging.getLogger(__name__)

VRUpdate = Literal["fresh", "pending", "gap", "invalid", "tracking_lost"]


def wrist_delta(previous: dict, vr: dict) -> tuple[float, float]:
    """接收端已归一化四元数。按最短转角比较，忽略符号翻转。"""
    displacement = float(np.linalg.norm(vr["wrist_pos"] - previous["wrist_pos"]))
    dot = abs(float(np.dot(vr["wrist_quat_wxyz"], previous["wrist_quat_wxyz"])))
    return displacement, degrees(2.0 * acos(min(dot, 1.0)))


class VRMotionTracker:
    """腕包和关键点独立到达。联合控制只在两路都推进后消费一个新样本。"""

    def __init__(self, teleoperator):
        self.config = teleoperator.config
        self.max_interval_ns = 1.5 * teleoperator.period_ns
        self.max_source_age_ns = self.config.vr_lifetime_ns - teleoperator.renewal_ns
        self.hand_enabled = teleoperator.hand_retargeter is not None
        sources = ("wrist", "landmarks") if self.hand_enabled else ("wrist",)
        self.fields = [(f"{src}_sequence_id", f"{src}_recv_ts_ns") for src in sources]
        self.reset()

    def reset(self):
        self._wrist: dict | None = None
        self._pair: dict | None = None

    @property
    def started(self) -> bool:
        return self._pair is not None

    def update(self, row, *, after_ns: int | None = None) -> tuple[VRUpdate, HandShape | None]:
        """返回本拍状态和新手形。短暂等包时仍检查单路运动，只有完整配对才推进跟踪时钟。"""
        vr = row.vr
        source_ns = int(vr["recv_ts_ns"])
        previous = self._pair
        if (
            previous is not None
            and row.control_timestamp_ns - int(previous["recv_ts_ns"]) >= self.config.vr_lifetime_ns
        ):
            return "tracking_lost", None
        before_anchor = after_ns is not None and source_ns <= after_ns
        if before_anchor and self._wrist is None:
            return "gap", None

        wrist = self._wrist
        if wrist is None or vr["wrist_sequence_id"] > wrist["wrist_sequence_id"]:
            jumped = wrist is not None and self._wrist_pose_jumped(wrist, row)
            self._wrist = vr
            self.wrist_control_ns = row.control_timestamp_ns
            if jumped:
                return "tracking_lost", None

        # 过晚的包仍参与腕速检查，但不能建立锚点或生成下一拍前就无法续租的目标。
        age = row.control_timestamp_ns - source_ns
        if before_anchor or age >= self.max_source_age_ns:
            return "gap", None
        shape = None
        if self.hand_enabled:
            skew = int(vr["wrist_recv_ts_ns"]) - int(vr["landmarks_recv_ts_ns"])
            if abs(skew) > self.config.vr_max_pair_skew_s * 1e9:
                return "gap", None
            if previous is None or vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]:
                try:
                    shape = hand_shape(vr["landmarks"])
                except HandTargetRejected:
                    return "invalid", None

        if previous is None or (after_ns is not None and int(previous["recv_ts_ns"]) <= after_ns):
            self._pair = vr
            return "gap", None
        if any(vr[seq] <= previous[seq] or vr[stamp] <= previous[stamp] for seq, stamp in self.fields):
            return ("pending" if age <= self.max_interval_ns else "gap"), shape
        self._pair = vr
        return "fresh", shape

    def _wrist_pose_jumped(self, previous, row) -> bool:
        vr = row.vr
        control_interval_ns = row.control_timestamp_ns - self.wrist_control_ns
        wrist_interval_ns = int(vr["wrist_recv_ts_ns"]) - int(previous["wrist_recv_ts_ns"])
        # TCP 可成批到包，两次新腕包的控制间隔和接收间隔共用同一单步上限。
        budget_s = min(max(control_interval_ns, wrist_interval_ns), self.max_interval_ns) / 1e9
        displacement_m, rotation_deg = wrist_delta(previous, vr)
        if (
            displacement_m <= self.config.vr_max_wrist_speed_m_s * budget_s
            and rotation_deg <= self.config.vr_max_wrist_angular_speed_deg_s * budget_s
        ):
            return False
        logger.warning("VR 腕姿突变，暂停跟随。位移 %.1f mm，转角 %.1f°", displacement_m * 1e3, rotation_deg)
        return True
