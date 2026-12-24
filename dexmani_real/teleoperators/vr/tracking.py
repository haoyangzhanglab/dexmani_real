"""示教和人工接管共用的 VR 连续性、锚定和候选目标。"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Literal

from dexmani_real.kinematics.robot_model import HandTargetRejected
from dexmani_real.observations import snapshot as obs
from dexmani_real.retargeting.landmarks import HandShape, extract_hand_shape
from dexmani_real.retargeting.wrist import WristTrackingLost, wrist_delta
from dexmani_real.utils.timing import max_continuous_interval_ns

if TYPE_CHECKING:
    from dexmani_real.robots.state import RobotState
    from dexmani_real.teleoperators.vr.recovery import VRRecovery
    from dexmani_real.teleoperators.vr.vr_teleoperator import TeleopAction

logger = logging.getLogger(__name__)
TrackingIssue = Literal["pending", "gap", "invalid", "tracking_lost"]
VRUpdate = Literal["fresh"] | TrackingIssue
VRWait = Literal["wait"] | TrackingIssue


class VRFollower:
    """只处理反馈和 VR 输入。控制权、保持、录制和提交由本轮实验管理。"""

    def __init__(self, teleoperator, channels):
        self.teleoperator = teleoperator
        self._connection_epoch = channels.vr_connection_epoch
        self._bound_epoch = self._connection_epoch.value
        self.config = teleoperator.config
        self.max_interval_ns = max_continuous_interval_ns(teleoperator.period_ns)
        self.max_source_age_ns = self.config.vr_lifetime_ns - teleoperator.renewal_ns
        self.hand_enabled = teleoperator.hand_retargeter is not None
        sources = ("wrist", "landmarks") if self.hand_enabled else ("wrist",)
        self._source_fields = [(f"{src}_sequence_id", f"{src}_recv_ts_ns") for src in sources]
        self.reset()

    def reset(self):
        self._wrist: dict | None = None
        self._wrist_control_ns = 0
        self._pair: dict | None = None

    @property
    def started(self) -> bool:
        return self._pair is not None

    @property
    def connected(self) -> bool:
        return self._connection_epoch.value == self._bound_epoch

    def begin(self) -> None:
        """只有显式按 V 才能选择当前连接。自动重新锚定沿用原连接。"""
        self._bound_epoch = self._connection_epoch.value
        self.reset()
        logger.info("等待臂手停稳和 VR 锚定。请保持右手可见、腕姿和手形稳定，提示接管成功后再动作。")

    def packet_issue(self, row: obs.Observation, now_ns: int) -> str | None:
        """重连后共享历史中可能仍是旧包，不能用它建立新锚点。"""
        if row.vr is not None and row.vr["connection_epoch"] != self._bound_epoch:
            return "vr_waiting_for_current_connection"
        return obs.source_issue("vr", row.vr, self.config.vr_stale_threshold_s, now_ns, clock="recv_ts_ns")

    def source_issue(self, row: obs.Observation) -> Literal["wait", "tracking_lost"] | None:
        """连接代次和包时效在求解前后都要核对。"""
        if not self.connected:
            return "tracking_lost"
        if self.packet_issue(row, time.monotonic_ns()):
            return "tracking_lost" if self.started else "wait"
        return None

    def follow(
        self, row, recovery: VRRecovery | None, *, unavailable: bool = False
    ) -> tuple[TeleopAction, RobotState | None] | VRWait:
        """等待保持期间继续检查已开始的腕姿跟踪。由调用方决定拒解后的处置。"""
        after = recovery.after_ns if recovery else None
        if unavailable and self.started:
            return "tracking_lost"
        if recovery and after is None and not self.started:
            return "wait"
        motion: VRUpdate
        if unavailable:
            motion, shape = "gap", None
        else:
            # 等保持回包时仍按腕包判断失跟。保持确认之前的完整帧不参加建锚。
            since = recovery.requested_ns if recovery and after is None else after
            motion, shape = self._update_pair(row, after_ns=since)
        if motion == "tracking_lost":
            return motion
        if recovery is None and motion != "fresh":
            return motion
        if recovery and (after is None or not recovery.ready(row, motion, shape)):
            return "wait"
        try:
            target = self.teleoperator.get_action(row, shape, reanchor=recovery is not None)
        except WristTrackingLost as exc:
            logger.warning("%s", exc)
            return "tracking_lost"
        initial = recovery.recheck() if recovery and target.command is not None else None
        return target, initial

    def _update_pair(self, row, *, after_ns: int | None) -> tuple[VRUpdate, HandShape | None]:
        """只有各路序号和来源时间都推进，才能用这组样本生成新目标。"""
        vr = row.vr
        previous = self._pair
        # 保持后允许丢失手形参考，仍须逐拍检查同一连接的腕姿连续性。
        last_seen = previous["recv_ts_ns"] if previous is not None else None
        if after_ns is not None and self._wrist is not None:
            last_seen = self._wrist["wrist_recv_ts_ns"]
        if last_seen is not None and row.control_timestamp_ns - last_seen >= self.config.vr_lifetime_ns:
            return "tracking_lost", None

        before_anchor = after_ns is not None and vr["recv_ts_ns"] <= after_ns
        if before_anchor and self._wrist is None:
            return "gap", None
        # 过晚或尚未配对的包仍参与腕速检查，不能等手形到达后才发现腕姿跳变。
        if not self._track_wrist(row):
            return "tracking_lost", None
        age = row.control_timestamp_ns - vr["recv_ts_ns"]
        if before_anchor or age >= self.max_source_age_ns:
            return "gap", None

        shape = None
        if self.hand_enabled:
            skew = vr["wrist_recv_ts_ns"] - vr["landmarks_recv_ts_ns"]
            if abs(skew) > self.config.vr_max_pair_skew_s * 1e9:
                return "gap", None
            if previous is None or vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]:
                try:
                    shape = extract_hand_shape(vr["landmarks"], self.teleoperator.hand_retargeter.config.landmarks)
                except HandTargetRejected:
                    return "invalid", None

        if previous is None or (after_ns is not None and previous["recv_ts_ns"] <= after_ns):
            self._pair = vr
            return "gap", None
        if any(vr[seq] <= previous[seq] or vr[stamp] <= previous[stamp] for seq, stamp in self._source_fields):
            return ("pending" if age <= self.max_interval_ns else "gap"), shape
        self._pair = vr
        return "fresh", shape

    def _track_wrist(self, row) -> bool:
        """按独立的腕包序号更新运动参考。重复的腕包不能缩短下一次测速间隔。"""
        vr = row.vr
        previous = self._wrist
        if previous is not None and vr["wrist_sequence_id"] <= previous["wrist_sequence_id"]:
            return True
        control_interval_ns = row.control_timestamp_ns - self._wrist_control_ns
        self._wrist, self._wrist_control_ns = vr, row.control_timestamp_ns
        if previous is None:
            return True

        wrist_interval_ns = vr["wrist_recv_ts_ns"] - previous["wrist_recv_ts_ns"]
        # TCP 可成批到包，两次新腕包的控制间隔和接收间隔共用同一单步上限。
        budget_s = min(max(control_interval_ns, wrist_interval_ns), self.max_interval_ns) / 1e9
        displacement_m, rotation_deg = wrist_delta(previous, vr)
        if (
            displacement_m <= self.config.vr_max_wrist_speed_m_s * budget_s
            and rotation_deg <= self.config.vr_max_wrist_angular_speed_deg_s * budget_s
        ):
            return True
        logger.warning("VR 腕姿突变，暂停跟随。位移 %.1f mm，转角 %.1f°", displacement_m * 1e3, rotation_deg)
        return False
