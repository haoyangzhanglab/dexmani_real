"""人工接管所需的 VR 追踪、手势锚定与臂手停稳判定。"""

import logging
import time
from collections import deque
from typing import Literal

import numpy as np

from dexmani_real.robot.xarm7.standstill import ArmStandstillTracker
from dexmani_real.robot.xhand.standstill import HandStandstillTracker
from dexmani_real.runtime.observation import VR_NEEDS, check_observation
from dexmani_real.teleop.tracking import VR_RECOVERY_SAMPLES, VRMotionTracker

logger = logging.getLogger(__name__)
ANCHOR_STABILITY_RAD = 0.001
ANCHOR_STABLE_SAMPLES = 3


class VRIntervention:
    """根据反馈建立相对映射，控制权和命令提交由试次负责。"""

    def __init__(self, session, dt_ns: int):
        self.runtime, self.robot = session.runtime, session.robot
        self.controller, self.channels = session.controller, session.sensors.channels
        self.arm_standstill = ArmStandstillTracker(self.runtime.arm)
        self.hand_standstill = HandStandstillTracker(self.runtime.hand)
        self.tracking = VRMotionTracker(self.controller.config, control_dt_ns=dt_ns, hand_enabled=True)
        self.handover_hold_ns: int | None = None
        self.recovery_wrist_times: deque[int] | None

    def begin(self, *, recovering: bool) -> None:
        self.recovery_wrist_times = deque(maxlen=VR_RECOVERY_SAMPLES) if recovering else None
        self.reset_tracking()

    def reset_tracking(self) -> None:
        """重新建立腕部基准，沿用本次接管对连续新帧的要求。"""
        self.tracking.reset()
        self.vr_epoch = self.channels.vr_connection_epoch.value
        self.reset_anchor()
        logger.info("等待臂手停稳和 VR 锚定。请保持右手可见、手形稳定，提示接管成功后再动作。")

    def reset_anchor(self) -> None:
        self.controller.clear()
        self.anchor_estimate = None
        self.stable_samples = 0
        if self.recovery_wrist_times is not None:
            self.recovery_wrist_times.clear()

    def valid_source(self, row, *, active: bool) -> bool:
        """连接中断时，正在跟随的臂手由试次先保持。等待锚定时只需重建映射。"""
        epoch = self.channels.vr_connection_epoch.value
        if not check_observation(row, self.runtime, VR_NEEDS) and row.vr["connection_epoch"] == epoch == self.vr_epoch:
            return True
        if not active:
            if epoch != self.vr_epoch:
                self.begin(recovering=True)
            else:
                self.tracking.reset()
                self.reset_anchor()
        return False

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
        if self.robot.hand_hold_overcurrent:
            return False
        # 针对本帧的查询起点检查 CRC，即使 owner 已在两次轮询之间恢复。
        hand_settled = self.hand_standstill.observe(
            row.hand[0], after_ns=max(hand_hold_ns, self.robot.hand_feedback_after_ns), observed_ns=now
        )
        return arm_settled and hand_settled

    def update(self, row, hand_hold_ns, *, active: bool) -> Literal["ready", "wait", "jump"]:
        """跳变交由试次处理。首次接管等待连续手势和臂手停稳，完成锚定后才接受该帧。"""
        motion = self.tracking.update(row, active=active)
        if motion is None:
            if not active and self.recovery_wrist_times:
                self.reset_anchor()
            return "wait"
        if motion.jumped:
            return "jump"
        if active:
            return "ready"
        if self.recovery_wrist_times is not None:
            if not motion.new_wrist or motion.pose_repeated:
                self.reset_anchor()
                return "wait"
            self.recovery_wrist_times.append(row.vr["wrist_recv_ts_ns"])
        return "ready" if motion.new_landmarks and self._anchor(row, hand_hold_ns) else "wait"

    def _anchor(self, row, hand_hold_ns) -> bool:
        previous = self.anchor_estimate
        estimate = self.controller.hand_retargeter.anchor_step(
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
        self.controller.reset(row, relative_hand_reference=estimate)
        return True
