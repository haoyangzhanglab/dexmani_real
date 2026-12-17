"""DAgger 的臂手停稳观测、VR 锚定与专家目标。"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Literal

import numpy as np

from dexmani_real.devices.arm.standstill import ArmStandstillTracker
from dexmani_real.devices.commands import RobotCommand
from dexmani_real.devices.hand.standstill import HandStandstillTracker
from dexmani_real.geometry.robot_model import HandTargetRejected
from dexmani_real.runtime import observation as obs
from dexmani_real.teleop.teleoperator import TeleopAction
from dexmani_real.teleop.tracker import VR_RECOVERY_SAMPLES, VRMotionTracker, VRUpdate

logger = logging.getLogger(__name__)
ANCHOR_STABILITY_M = 0.002
ANCHOR_STABLE_INTERVALS = 3
VRPause = Literal["wait", "repeat", "reanchor"]


class VRIntervention:
    """只处理反馈和 VR 输入。控制权、保持、录制和提交由本轮实验管理。"""

    def __init__(self, runtime, robot, teleoperator, channels):
        self.runtime, self.robot = runtime, robot
        self.teleoperator, self.channels = teleoperator, channels
        self.arm_standstill = ArmStandstillTracker(runtime.arm)
        self.hand_standstill = HandStandstillTracker(runtime.hand)
        self.tracking = VRMotionTracker(teleoperator)
        self._standstill_after_ns: int | None = None
        self.recovery_wrist_times: deque[int] | None = None

    def begin(self, *, recovering: bool) -> None:
        """每次接管都重建 VR 基准，跟踪中断后还要累计连续的新腕包。"""
        self.recovery_wrist_times = deque(maxlen=VR_RECOVERY_SAMPLES) if recovering else None
        self.tracking.reset()
        self.vr_epoch = self.channels.vr_connection_epoch.value
        self._reset_anchor()
        logger.info("等待臂手停稳和 VR 锚定。请保持右手可见、手形稳定，提示接管成功后再动作。")

    def before_tick(self, *, active: bool) -> Literal["wait", "reanchor"] | None:
        """拍间也累计停稳。反馈中断时，跟踪中的手要重新锚定，等待中的手清空估计。"""
        if active:
            return "reanchor" if self.robot.hand_feedback_pending else None
        self.observe_standstill()
        if self._standstill_after_ns is not None and not self.robot.hand_feedback_pending:
            return None
        self._reset_anchor()
        return "wait"

    def _source_issue(self, row, *, active: bool) -> Literal["wait", "reanchor"] | None:
        """连接代次和包时效在求解前后都要核对。"""
        epoch = self.channels.vr_connection_epoch.value
        if epoch == self.vr_epoch and not obs.vr_issue(row, self.runtime, epoch=epoch, now_ns=time.monotonic_ns()):
            return None
        if active or epoch != self.vr_epoch:
            return "reanchor"
        self.tracking.reset()
        self._reset_anchor()
        return "wait"

    def target(self, row, *, active: bool, skipped: int) -> TeleopAction | VRPause:
        """首个目标必须经过停稳和相对锚定。重复帧不产生新目标。"""
        if issue := self._source_issue(row, active=active):
            return issue
        if skipped and not active:
            self._reset_anchor()
        motion = self.tracking.update(row)
        if motion is None:
            if active:
                return "repeat"
            if self.recovery_wrist_times:
                self._reset_anchor()
            return "wait"
        if motion.jumped:
            return "reanchor"
        anchor = None
        if not active:
            anchor = self._stable_hand(row, motion)
            if anchor is None:
                return "wait"
        return self.teleoperator.get_action(row, control_ns=time.monotonic_ns(), relative_hand_vectors=anchor)

    def checked_command(self, row, target: TeleopAction, *, active: bool) -> RobotCommand | Literal["wait", "reanchor"]:
        """求解期间可能断连或移动。新锚点失稳只需原地重试，拒解则重新接管。"""
        settled = active or target.command is None or self.observe_standstill()
        if issue := self._source_issue(row, active=active):
            return issue
        if target.command is None:
            logger.warning("VR 目标被拒绝，重新锚定：%s", target.reason)
            return "reanchor"
        if not settled:
            self.begin(recovering=self.recovery_wrist_times is not None)
            return "wait"
        return target.command

    def _reset_anchor(self) -> None:
        self.teleoperator.clear()
        self.window_start: np.ndarray | None = None
        self.stable_intervals = 0
        if self.recovery_wrist_times is not None:
            self.recovery_wrist_times.clear()

    def reset_standstill(self, *, confirmed: bool) -> None:
        """交接开始或保持回执变化时重置臂手窗口。未确认前不累计停稳时间。"""
        self._standstill_after_ns = time.monotonic_ns() if confirmed else None
        self.arm_standstill.reset()
        self.hand_standstill.reset()
        self._reset_anchor()

    def observe_standstill(self, row=None) -> bool:
        """复用刚核对过的观测，计算或阻塞之后改读新快照。重复反馈不能延长停稳窗口。"""
        if row is None:
            row = self.robot.read_state()
            row.require_feedback(self.runtime.arm, self.runtime.hand)
        after = self._standstill_after_ns
        if after is None:
            return False
        now = time.monotonic_ns()
        arm_settled = int(row.arm["timestamp_ns"][0]) >= after and self.arm_standstill.observe(row.arm, observed_ns=now)
        # 针对本帧的查询起点检查 CRC，即使 owner 已在两次轮询之间恢复。
        hand_settled = self.hand_standstill.observe(
            row.hand[0], after_ns=max(after, self.robot.hand_feedback_after_ns), observed_ns=now
        )
        return arm_settled and hand_settled

    def _stable_hand(self, row, motion: VRUpdate) -> np.ndarray | None:
        """保持确认后的新关键点推进稳定窗口。以通过检查的当前帧作为接管零点。"""
        after = self._standstill_after_ns
        if after is None or row.vr["recv_ts_ns"] <= after:
            return None
        if self.recovery_wrist_times is not None:
            if not motion.advances_recovery:
                self._reset_anchor()
                return None
            self.recovery_wrist_times.append(row.vr["wrist_recv_ts_ns"])
        if not motion.new_landmarks:
            return None
        try:
            vectors = self.teleoperator.hand_retargeter.geometry.vectors(row.vr["landmarks"])
        except HandTargetRejected:
            self._reset_anchor()
            return None
        # 以窗口起点检查手形稳定性，避免优化器收敛速度影响接管。
        if (
            self.window_start is None
            or np.max(np.linalg.norm(vectors - self.window_start, axis=1)) > ANCHOR_STABILITY_M
        ):
            self.window_start = vectors
            self.stable_intervals = 0
            return None
        self.stable_intervals += 1
        if self.stable_intervals < ANCHOR_STABLE_INTERVALS or not self.observe_standstill(row):
            return None
        window = self.recovery_wrist_times
        if window is not None and (
            len(window) < VR_RECOVERY_SAMPLES or not self.arm_standstill.stable_since(window[0])
        ):
            return None
        return vectors
