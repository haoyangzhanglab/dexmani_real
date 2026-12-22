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
VRPause = Literal["wait", "pending", "gap", "reanchor", "tracking_lost"]


class VRIntervention:
    """只处理反馈和 VR 输入。控制权、保持、录制和提交由本轮实验管理。"""

    def __init__(self, robot, teleoperator, channels):
        self.teleoperator, self.channels = teleoperator, channels
        self.robot = robot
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
        if epoch != self.vr_epoch:
            return "tracking_lost"
        if obs.vr_issue(row, self.teleoperator.config, epoch=epoch, now_ns=time.monotonic_ns()):
            return "tracking_lost" if self.tracking.started else "wait"
        return None

    def pause_phase(self, reason: VRPause) -> Literal["TAKEOVER_PENDING", "EXPERT_PAUSED"] | None:
        """短缺口在剩余租期内等待。锚定失效可重新对齐，跟踪丢失须再次按 V。"""
        if reason == "wait" or (reason in ("pending", "gap") and self.teleoperator.can_wait(self.robot.targets)):
            return None
        return "TAKEOVER_PENDING" if reason == "reanchor" else "EXPERT_PAUSED"

    def sample(self, tick, *, active, paused):
        """拍间累计停稳。等待制动时已开始的跟踪仍要检查腕姿跳变。"""
        if tick is None:
            if not active and not paused and not self.robot.arm_hold_pending:
                self.recovery.observe()
            return None
        sampling = active or self.recovery.after_ns is not None
        if not paused and not self.tracking.started and (not sampling or self.robot.arm_hold_pending):
            return None
        return obs.read_vr_observation(self.channels, self.robot, tick=tick)

    def target(self, row, *, active: bool) -> tuple[TeleopAction, RobotState | None] | VRPause:
        """首个目标必须经过停稳和相对锚定。重复帧不产生新目标。"""
        if issue := self.source_issue(row):
            return issue
        after = None if active else self.recovery.after_ns
        motion, shape = self.tracking.update(row, after_ns=after)
        if motion == "tracking_lost":
            return motion
        if active:
            if motion == "invalid":
                return "reanchor"
            if motion != "fresh":
                return motion
        elif after is None or not self.recovery.ready(row, motion, shape):
            return "wait"
        try:
            target = self.teleoperator.get_action(row, shape, reanchor=not active)
        except WristTrackingLost as exc:
            logger.warning("%s", exc)
            return "tracking_lost"
        if target.command is None:
            logger.warning("VR 目标被拒绝，重新锚定：%s", target.reason)
            return "reanchor"
        if active:
            return target, None
        initial = self.recovery.recheck()
        return (target, initial) if initial is not None else "wait"
