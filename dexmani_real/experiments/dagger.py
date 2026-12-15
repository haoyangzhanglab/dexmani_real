"""DAgger 的臂手停稳观测、VR 锚定与专家目标。"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Literal

import numpy as np

from dexmani_real.robot.xarm7.standstill import ArmStandstillTracker
from dexmani_real.robot.xhand.standstill import HandStandstillTracker
from dexmani_real.sensors import observation as obs
from dexmani_real.teleop.tracking import VR_RECOVERY_SAMPLES, VRMotionTracker
from dexmani_real.teleop.vr import TeleopAction

logger = logging.getLogger(__name__)
ANCHOR_STABILITY_RAD = 0.001
ANCHOR_STABLE_SAMPLES = 3


class VRIntervention:
    """只处理反馈和 VR 输入。控制权、保持、录制和提交由本轮实验管理。"""

    def __init__(self, runtime, robot, teleoperator, channels, *, control_dt_ns: int):
        self.runtime, self.robot = runtime, robot
        self.teleoperator, self.channels = teleoperator, channels
        self.arm_standstill = ArmStandstillTracker(runtime.arm)
        self.hand_standstill = HandStandstillTracker(runtime.hand)
        self.tracking = VRMotionTracker(teleoperator.config, control_dt_ns=control_dt_ns, hand_enabled=True)
        self.handover_hold_ns: int | None = None
        self.recovery_wrist_times: deque[int] | None = None

    def begin(self, *, recovering: bool) -> None:
        self.recovery_wrist_times = deque(maxlen=VR_RECOVERY_SAMPLES) if recovering else None
        self.reset_tracking()

    def check_source(self, row, *, active: bool) -> Literal["ready", "wait", "reanchor"]:
        """连接代次和包时效在求解前后都要核对。"""
        epoch = self.channels.vr_connection_epoch.value
        if (
            not obs.check_observation(row, self.runtime, obs.VR_NEEDS)
            and row.vr["connection_epoch"] == epoch == self.vr_epoch
        ):
            return "ready"
        if active or epoch != self.vr_epoch:
            return "reanchor"
        self.tracking.reset()
        self.reset_anchor()
        return "wait"

    def target(self, row, *, active: bool, hand_hold_ns: int) -> TeleopAction | Literal["wait", "repeat", "reanchor"]:
        """首个目标必须经过停稳和相对锚定。重复帧不产生新目标。"""
        motion = self.tracking.update(row, active=active)
        if motion is None:
            if active:
                return "repeat"
            if self.recovery_wrist_times:
                self.reset_anchor()
            return "wait"
        if motion.jumped:
            return "reanchor"
        if not active and not self._anchor(row, motion, hand_hold_ns):
            return "wait"
        return self.teleoperator.get_action(row, control_ns=time.monotonic_ns())

    def reset_tracking(self) -> None:
        """原地重试保留本次接管的恢复窗口。"""
        self.tracking.reset()
        self.vr_epoch = self.channels.vr_connection_epoch.value
        self.reset_anchor()
        logger.info("等待臂手停稳和 VR 锚定。请保持右手可见、手形稳定，提示接管成功后再动作。")

    def reset_anchor(self) -> None:
        self.teleoperator.clear()
        self.anchor_estimate = None
        self.stable_samples = 0
        if self.recovery_wrist_times is not None:
            self.recovery_wrist_times.clear()

    def reset_standstill(self, confirmed: bool) -> None:
        self.handover_hold_ns = time.monotonic_ns() if confirmed else None
        self.arm_standstill.reset()

    def observe_standstill(self, hand_hold_ns: int | None, row=None) -> bool:
        """复用刚核对过的观测，计算或阻塞之后改读新快照。重复反馈不能延长停稳窗口。"""
        if row is None:
            row = self.robot.read_state()
            row.require_feedback(self.runtime.arm, self.runtime.hand)
        if self.handover_hold_ns is None or hand_hold_ns is None:
            return False
        now = time.monotonic_ns()
        arm_settled = int(row.arm["timestamp_ns"][0]) >= self.handover_hold_ns and self.arm_standstill.observe(
            row.arm, observed_ns=now
        )
        # 针对本帧的查询起点检查 CRC，即使 owner 已在两次轮询之间恢复。
        hand_settled = self.hand_standstill.observe(
            row.hand[0], after_ns=max(hand_hold_ns, self.robot.hand_feedback_after_ns), observed_ns=now
        )
        return arm_settled and hand_settled

    def _anchor(self, row, motion, hand_hold_ns: int) -> bool:
        """恢复时先累计新腕包。只有新关键点才推进手形估计。"""
        if self.recovery_wrist_times is not None:
            if not motion.new_wrist or motion.pose_repeated:
                self.reset_anchor()
                return False
            self.recovery_wrist_times.append(row.vr["wrist_recv_ts_ns"])
        if not motion.new_landmarks:
            return False
        previous = self.anchor_estimate
        estimate = self.teleoperator.hand_retargeter.anchor_step(
            row.vr["landmarks"],
            previous,
            self.runtime.execution.control_dt_s,
            filter_timestamp_ns=int(row.vr["landmarks_recv_ts_ns"]),
            sequence_id=int(row.vr["landmarks_sequence_id"]),
        )
        if estimate is None:
            self.reset_anchor()
            return False
        self.anchor_estimate = estimate
        stable = previous is not None and np.max(np.abs(previous - estimate)) <= ANCHOR_STABILITY_RAD
        self.stable_samples = self.stable_samples + 1 if stable else 0
        # 人手估计可与机械臂减速同时进行；只在两个参考都就绪时锁定锚点。
        if self.stable_samples < ANCHOR_STABLE_SAMPLES or row.vr["recv_ts_ns"] <= self.handover_hold_ns:
            return False
        row.require_feedback(self.runtime.arm, self.runtime.hand)  # 人手估计可能耗尽本拍的反馈时限。
        if not self.observe_standstill(hand_hold_ns, row):
            return False
        if self.recovery_wrist_times is not None and (
            len(self.recovery_wrist_times) < VR_RECOVERY_SAMPLES
            or not self.arm_standstill.stable_since(self.recovery_wrist_times[0])
        ):
            return False
        self.teleoperator.reset(row, relative_hand_reference=estimate)
        return True
