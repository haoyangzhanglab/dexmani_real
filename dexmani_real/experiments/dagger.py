"""DAgger 人工接管。只记录专家动作，交接前确认臂手停稳。"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.control.ik import IKReferenceError
from dexmani_real.geometry.robot_model import HandTargetRejected
from dexmani_real.robot.xarm7.standstill import ArmStandstillTracker
from dexmani_real.robot.xhand.standstill import HandStandstillTracker
from dexmani_real.sensors import observation as obs
from dexmani_real.teleop.tracking import VR_RECOVERY_SAMPLES, VRMotionTracker
from dexmani_real.teleop.vr import StartPoseRejected

if TYPE_CHECKING:
    from dexmani_real.experiments.rollout import PolicyRollout

logger = logging.getLogger(__name__)
ANCHOR_STABILITY_RAD = 0.001
ANCHOR_STABLE_SAMPLES = 3


class VRIntervention:
    """从请求接管到交回策略。沿用本轮时钟、设备提交与录制入口。"""

    def __init__(self, rollout: PolicyRollout):
        self.runtime, self.robot = rollout.runtime, rollout.robot
        assert rollout.channels is not None  # DAgger 会话总会启动 VR 和相机。
        self.teleoperator, self.channels = rollout.teleoperator, rollout.channels
        self.arm_standstill = ArmStandstillTracker(self.runtime.arm)
        self.hand_standstill = HandStandstillTracker(self.runtime.hand)
        self.tracking = VRMotionTracker(
            self.teleoperator.config, control_dt_ns=rollout.scheduler.dt_ns, hand_enabled=True
        )
        self.handover_hold_ns: int | None = None
        self.recovery_wrist_times: deque[int] | None = None

    def handover(self, rollout: PolicyRollout, *, to_expert: bool) -> None:
        """离开连续示范时断段。重新锚定沿用保持时钟，不能延长旧目标有效期。"""
        previous = rollout.phase
        if previous == "EXPERT":
            if self._expired(rollout):
                return
            assert rollout.recorder is not None
            rollout.recorder.mark_gap()
        if not to_expert:
            self.teleoperator.clear()
            rollout.phase = "RETURN_PENDING"
            rollout.refresh_hold(start=True)
            logger.info("交还策略，保持至首条新预测提交。")
            return

        if previous != "TAKEOVER_PENDING":
            rollout.phase = "TAKEOVER_PENDING"
            rollout.refresh_hold(start=previous in ("RUNNING", "EXPERT"))
        recovering = previous in ("TAKEOVER_PENDING", "EXPERT")
        self.recovery_wrist_times = deque(maxlen=VR_RECOVERY_SAMPLES) if recovering else None
        self.reset_tracking()

    def step(self, rollout: PolicyRollout) -> None:
        """接管前累计停稳反馈，接管后只录制完整提交的人工目标。"""
        active = rollout.phase == "EXPERT"
        if not active:
            self.observe_standstill(rollout.hand_hold_ns)
        elif self._expired(rollout):
            return
        if rollout.hand_hold_ns is None or self.robot.hand_feedback_pending:
            if active:
                self.handover(rollout, to_expert=True)
            else:
                self.reset_anchor()
            rollout.advance_slot()
            return

        recorder = rollout.recorder
        assert recorder is not None
        skipped = rollout.advance_slot(recorder if active else None)
        if skipped is None:
            return
        if skipped and not active:
            self.reset_anchor()
        row = obs.read_observation(self.channels, self.robot, needs=obs.VR_RECORDING_NEEDS)
        if not self._valid(rollout, row):
            return

        motion = self.tracking.update(row, active=active)
        if motion is None:
            if not active:
                if self.recovery_wrist_times:
                    self.reset_anchor()
                return
            # 重复帧不续租。原目标还能覆盖下一拍时只断段，否则立即保持。
            clock = rollout.scheduler
            if not clock.arm_expired(time.monotonic_ns() + clock.dt_ns):
                recorder.mark_gap()
                return
        if motion is None or motion.jumped:
            self.handover(rollout, to_expert=True)
            return
        try:
            if active or self._anchor(row, motion, rollout.hand_hold_ns):
                self._submit(rollout, row, recorder)
        except (StartPoseRejected, IKReferenceError, HandTargetRejected) as exc:
            rollout.stop(str(exc))

    def _submit(self, rollout: PolicyRollout, row, recorder):
        taking_over = rollout.phase == "TAKEOVER_PENDING"
        target = self.teleoperator.get_action(row, control_ns=time.monotonic_ns())
        rollout.check_motion()
        recorder.check_error()
        command = target.command
        settled = not taking_over or command is None or self.observe_standstill(rollout.hand_hold_ns)
        # 求解与首条目标的额外反馈读取结束后，复核时间、VR 连接和录制来源。
        if rollout.duration_expired():
            return
        expires = row.control_timestamp_ns + int(self.teleoperator.config.target_max_age_s * 1e9)
        if self._expired(rollout, expires) or not self._valid(rollout, row):
            return
        if command is None:
            logger.warning("VR 目标被拒绝，重新锚定：%s", target.reason)
            self.handover(rollout, to_expert=True)
            return
        if not settled:
            self.reset_tracking()
            return
        submission = rollout.submit_action(command, expires_ns=expires)
        if rollout.commit_teleop_action(row, submission, target) and taking_over:
            rollout.phase = "EXPERT"
            logger.info("人工控制已接管。")

    @staticmethod
    def _expired(rollout: PolicyRollout, expires_ns: int | None = None) -> bool:
        now = time.monotonic_ns()
        if (rollout.phase == "EXPERT" and rollout.scheduler.arm_expired(now)) or (
            expires_ns is not None and now >= expires_ns
        ):
            rollout.stop("target_expired")
            return True
        return False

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

    def _valid(self, rollout: PolicyRollout, row) -> bool:
        if not rollout.sources_valid(row, live=True):
            return False
        epoch = self.channels.vr_connection_epoch.value
        if (
            not obs.check_observation(row, self.runtime, obs.VR_NEEDS)
            and row.vr["connection_epoch"] == epoch == self.vr_epoch
        ):
            return True
        if rollout.phase == "EXPERT" or epoch != self.vr_epoch:
            self.handover(rollout, to_expert=True)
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
