"""示教和人工接管共用的 VR 连续性、锚定和候选目标。"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Literal

from dexmani_real.devices.commands import HandFeedbackGap
from dexmani_real.geometry.robot_model import HandTargetRejected
from dexmani_real.runtime import observation as obs
from dexmani_real.teleop.retargeting.landmarks import HandShape, hand_shape
from dexmani_real.teleop.wrist import WristTrackingLost, wrist_delta

if TYPE_CHECKING:
    from dexmani_real.devices.commands import CommandSubmission
    from dexmani_real.devices.state import RobotState
    from dexmani_real.runtime.episode import Episode
    from dexmani_real.teleop.recovery import VRRecovery
    from dexmani_real.teleop.teleoperator import TeleopAction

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
            motion, shape = self._update(row, after_ns=after)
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

    def _update(self, row, *, after_ns: int | None) -> tuple[VRUpdate, HandShape | None]:
        """返回本拍状态和新手形。短暂等包时仍检查单路运动，只有完整配对才推进跟踪时钟。"""
        vr = row.vr
        source_ns = vr["recv_ts_ns"]
        previous = self._pair
        if previous is not None and row.control_timestamp_ns - previous["recv_ts_ns"] >= self.config.vr_lifetime_ns:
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
            skew = vr["wrist_recv_ts_ns"] - vr["landmarks_recv_ts_ns"]
            if abs(skew) > self.config.vr_max_pair_skew_s * 1e9:
                return "gap", None
            if previous is None or vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]:
                try:
                    shape = hand_shape(vr["landmarks"])
                except HandTargetRejected:
                    return "invalid", None

        if previous is None or (after_ns is not None and previous["recv_ts_ns"] <= after_ns):
            self._pair = vr
            return "gap", None
        if any(vr[seq] <= previous[seq] or vr[stamp] <= previous[stamp] for seq, stamp in self.fields):
            return ("pending" if age <= self.max_interval_ns else "gap"), shape
        self._pair = vr
        return "fresh", shape

    def _wrist_pose_jumped(self, previous, row) -> bool:
        vr = row.vr
        control_interval_ns = row.control_timestamp_ns - self.wrist_control_ns
        wrist_interval_ns = vr["wrist_recv_ts_ns"] - previous["wrist_recv_ts_ns"]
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


def submit_vr_target(
    episode: Episode,
    row: obs.Observation,
    target: TeleopAction,
    initial: RobotState | None,
    *,
    source: Literal["teleop", "expert"],
    expires_ns: int | None,
) -> CommandSubmission | Literal["wait", "hand_feedback", "tracking_lost"]:
    """示教和接管共用提交与缺口判定。只有示教允许按原租期重发，成功后的计数和参考由调用方更新。"""
    if expires_ns is None:
        episode.skip("target_expiring")
        return "wait" if episode.finished else "tracking_lost"
    command = target.command
    if command is None:
        # 接管拒解在控制权复核前已转为重新锚定，绝不能重发策略目标。
        if source != "teleop":
            raise ValueError("expert takeover requires a new target")
        episode.skip("target_rejected")
        previous = episode.targets.last
        if previous is None:
            episode.teleoperator.clear()
            return "wait"
        if not episode.teleoperator.can_wait(episode.targets):
            return "tracking_lost"
        command, expires_ns = previous.command, previous.arm_expires_ns
    try:
        submission = episode.submit_target(
            command,
            source=source,
            request=target.request,
            resend=target.command is None,
            mapping=target.anchor_mode,
            stream_from=row,
            arm_expires_ns=expires_ns,
            initial_state=initial,
        )
    except HandFeedbackGap:
        episode.skip("hand_feedback")
        return "hand_feedback"
    if submission is not None:
        return submission
    episode.mark_gap()
    return "wait" if episode.teleoperator.can_wait(episode.targets) else "hand_feedback"
