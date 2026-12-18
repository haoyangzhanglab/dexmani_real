"""DAgger 的臂手停稳观测、VR 锚定与专家目标。"""

from __future__ import annotations

import logging
import time
from typing import Literal

from dexmani_real.devices.state import RobotState
from dexmani_real.runtime import observation as obs
from dexmani_real.teleop.recovery import VRRecovery
from dexmani_real.teleop.teleoperator import TeleopAction
from dexmani_real.teleop.tracker import VRMotionTracker
from dexmani_real.teleop.wrist import WristTrackingLost

logger = logging.getLogger(__name__)
VRPause = Literal["wait", "repeat", "gap", "reanchor", "tracking_lost"]


class VRIntervention:
    """只处理反馈和 VR 输入。控制权、保持、录制和提交由本轮实验管理。"""

    def __init__(self, runtime, robot, teleoperator, channels):
        self.runtime = runtime
        self.teleoperator, self.channels = teleoperator, channels
        self.recovery = VRRecovery(robot, teleoperator)
        self.tracking = VRMotionTracker(teleoperator)

    def begin(self) -> None:
        """只有显式按 V 才能选择当前连接。自动重新锚定沿用原连接。"""
        self.recovery.requested_ns = time.monotonic_ns()
        self.vr_epoch = self.channels.vr_connection_epoch.value
        self.tracking.reset()
        logger.info("等待臂手停稳和 VR 锚定。请保持右手可见、腕姿和手形稳定，提示接管成功后再动作。")

    def source_issue(self, row) -> Literal["wait", "tracking_lost"] | None:
        """连接代次和包时效在求解前后都要核对。"""
        epoch = self.channels.vr_connection_epoch.value
        if epoch == self.vr_epoch and not obs.vr_issue(row, self.runtime, epoch=epoch, now_ns=time.monotonic_ns()):
            return None
        if self.tracking.started or epoch != self.vr_epoch:
            return "tracking_lost"
        return "wait"

    def target(self, row, *, active: bool) -> tuple[TeleopAction, RobotState | None] | VRPause:
        """首个目标必须经过停稳和相对锚定。重复帧不产生新目标。"""
        if issue := self.source_issue(row):
            return issue
        motion = self.tracking.update(row, after_ns=None if active else self.recovery.after_ns)
        if motion in ("jump", "lost"):
            return "tracking_lost"
        if active:
            if motion != "fresh":
                return "gap" if motion is None else "repeat"
        elif self.recovery.after_ns is None or not self.recovery.ready(row, motion):
            return "wait"
        anchor = None if active else self.recovery.vectors
        try:
            target = self.teleoperator.get_action(row, control_ns=time.monotonic_ns(), relative_hand_vectors=anchor)
        except WristTrackingLost as exc:
            logger.warning("%s", exc)
            return "tracking_lost"
        # 首步复用最后一次停稳实测，失稳则原地重试。
        initial = self.recovery.recheck() if not active and target.command is not None else None
        if target.command is None:
            logger.warning("VR 目标被拒绝，重新锚定：%s", target.reason)
            return "reanchor"
        if not active and initial is None:
            self.teleoperator.clear()
            self.recovery.window.reset()
            return "wait"
        return target, initial

    def reset_standstill(self, confirmed_ns: int | None) -> None:
        self.teleoperator.clear()
        self.recovery.reset(confirmed_ns)
