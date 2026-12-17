"""DAgger 的臂手停稳观测、VR 锚定与专家目标。"""

from __future__ import annotations

import logging
import time
from typing import Literal

import numpy as np

from dexmani_real.devices.arm.standstill import ArmStandstillTracker
from dexmani_real.devices.hand.standstill import HAND_STANDSTILL_DWELL_NS, HandStandstillTracker
from dexmani_real.devices.state import RobotState
from dexmani_real.geometry.robot_model import (
    FEEDBACK_POSITION_ROUNDOFF_RAD,
    XHAND_RATED_LIMITS,
    XHAND_SDK_JOINT_NAMES,
    HandTargetRejected,
    hand_reference_from_feedback,
)
from dexmani_real.runtime import observation as obs
from dexmani_real.teleop.teleoperator import StartPoseRejected, TeleopAction
from dexmani_real.teleop.tracker import VRMotionTracker

logger = logging.getLogger(__name__)
ANCHOR_STABILITY_M = 0.002
ANCHOR_STABLE_INTERVALS = 3
VRPause = Literal["wait", "repeat", "reanchor", "tracking_lost"]


class VRIntervention:
    """只处理反馈和 VR 输入。控制权、保持、录制和提交由本轮实验管理。"""

    def __init__(self, runtime, robot, teleoperator, channels):
        self.runtime, self.robot = runtime, robot
        self.teleoperator, self.channels = teleoperator, channels
        self.arm_standstill = ArmStandstillTracker(runtime.arm)
        self.hand_standstill = HandStandstillTracker(runtime.hand)
        self.tracking = VRMotionTracker(teleoperator)
        self._standstill_after_ns: int | None = None
        self.hand_wait_until_ns: int | None = None

    def begin(self) -> None:
        """按 V 后只接受本连接的新样本。以当前姿态重建基准，不继承旧位移。"""
        self.requested_ns = time.monotonic_ns()
        self.hand_wait_until_ns = None
        self.tracking.reset()
        self.vr_epoch = self.channels.vr_connection_epoch.value
        self._reset_anchor()
        logger.info("等待臂手停稳和 VR 锚定。请保持右手可见、手形稳定，提示接管成功后再动作。")

    def before_tick(self, *, active: bool, due: bool) -> Literal["wait", "reanchor"] | None:
        """拍间也累计停稳。反馈中断时，跟踪中的手要重新锚定，等待中的手清空估计。"""
        if active:
            return "reanchor" if self.robot.hand_feedback_pending else None
        if not due:
            self.observe_standstill()
        if self._standstill_after_ns is not None and not self.robot.hand_feedback_pending:
            return None
        self._reset_anchor()
        return "wait"

    def _source_issue(self, row, *, active: bool) -> Literal["wait", "tracking_lost"] | None:
        """连接代次和包时效在求解前后都要核对。"""
        epoch = self.channels.vr_connection_epoch.value
        if epoch == self.vr_epoch and not obs.vr_issue(row, self.runtime, epoch=epoch, now_ns=time.monotonic_ns()):
            return None
        if active or epoch != self.vr_epoch:
            return "tracking_lost"
        self.tracking.reset()
        self._reset_anchor()
        return "wait"

    def target(self, row, *, active: bool, skipped: int) -> tuple[TeleopAction, RobotState | None] | VRPause:
        """首个目标必须经过停稳和相对锚定。重复帧不产生新目标。"""
        settled = not active and self.observe_standstill(row) is not None
        if issue := self._source_issue(row, active=active):
            return issue
        motion = self.tracking.update(row)
        if motion == "jump":
            return "tracking_lost"
        if motion is None:
            if active:
                return "repeat"
            self._reset_anchor()
            return "wait"
        anchor = None
        if not active:
            if skipped:
                self._reset_anchor()
            anchor = self._stable_hand(row)
            if anchor is None or not settled or not self._hand_start_ready(row):
                return "wait"
        target = self.teleoperator.get_action(row, control_ns=time.monotonic_ns(), relative_hand_vectors=anchor)
        # 求解期间可能断连或移动。首步复用最后一次停稳实测，失稳则原地重试。
        initial = self.observe_standstill() if not active and target.command is not None else None
        if issue := self._source_issue(row, active=active):
            return issue
        if target.command is None:
            logger.warning("VR 目标被拒绝，重新锚定：%s", target.reason)
            return "reanchor"
        if not active and initial is None:
            self._reset_anchor()
            return "wait"
        return target, initial

    def _hand_start_ready(self, row) -> bool:
        """已停稳且无告警。实测超出操作范围时只等新反馈，不将裁剪值作为抓握锚点。"""
        q = row.hand["qpos"][0]
        deviation = np.maximum(self.robot.hand_lower - q, q - self.robot.hand_upper)
        if deviation.max() <= FEEDBACK_POSITION_ROUNDOFF_RAD:
            self.hand_wait_until_ns = None
            return True
        hand_reference_from_feedback(q, *XHAND_RATED_LIMITS)
        joint = int(np.argmax(deviation))
        detail = f"{XHAND_SDK_JOINT_NAMES[joint]} 超出操作范围 {np.rad2deg(deviation[joint]):.3f}°"
        now = time.monotonic_ns()
        if self.hand_wait_until_ns is None:
            self.hand_wait_until_ns = now + HAND_STANDSTILL_DWELL_NS
            logger.warning("%s，保持并等待手部实测恢复。", detail)
        elif now >= self.hand_wait_until_ns:
            raise StartPoseRejected(f"接管手部起点持续越界，{detail}")
        return False

    def _reset_anchor(self) -> None:
        self.teleoperator.clear()
        self.window_start: np.ndarray | None = None
        self.stable_intervals = 0

    def reset_standstill(self, *, confirmed: bool) -> None:
        """交接开始或保持回执变化时重置臂手窗口。未确认前不累计停稳时间。"""
        self._standstill_after_ns = time.monotonic_ns() if confirmed else None
        self.arm_standstill.reset()
        self.hand_standstill.reset()
        self._reset_anchor()

    def observe_standstill(self, row=None) -> RobotState | None:
        """复用刚核对过的观测，计算或阻塞之后改读新快照。重复反馈不能延长停稳窗口。"""
        if row is None:
            row = self.robot.read_state()
            row.require_feedback(self.runtime.arm, self.runtime.hand)
        after = self._standstill_after_ns
        if after is None:
            return None
        now = time.monotonic_ns()
        arm_settled = int(row.arm["timestamp_ns"][0]) >= after and self.arm_standstill.observe(row.arm, observed_ns=now)
        # 针对本帧的查询起点检查 CRC，即使 owner 已在两次轮询之间恢复。
        hand_settled = self.hand_standstill.observe(
            row.hand[0], after_ns=max(after, self.robot.hand_feedback_after_ns), observed_ns=now
        )
        return row if arm_settled and hand_settled else None

    def _stable_hand(self, row) -> np.ndarray | None:
        """保持确认后的新关键点推进稳定窗口。以通过检查的当前帧作为接管零点。"""
        after = self._standstill_after_ns
        if after is None or row.vr["recv_ts_ns"] <= max(after, self.requested_ns):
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
            self.anchor_start_ns = int(row.vr["wrist_recv_ts_ns"])
            self.stable_intervals = 0
            return None
        self.stable_intervals += 1
        if self.stable_intervals < ANCHOR_STABLE_INTERVALS:
            return None
        if not self.arm_standstill.stable_since(self.anchor_start_ns):
            self._reset_anchor()
            return None
        return vectors
