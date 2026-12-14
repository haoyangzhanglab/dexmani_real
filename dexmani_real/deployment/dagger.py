"""策略试次中的 VR 人工接管，同一个控制线程拥有设备与录制。"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.control.ik import IKReferenceError
from dexmani_real.deployment.rollout import Rollout
from dexmani_real.robot.model import HandTargetRejected
from dexmani_real.robot.xarm7.standstill import ArmStandstillTracker
from dexmani_real.robot.xhand.standstill import HandStandstillTracker
from dexmani_real.runtime.observation import (
    VR_NEEDS,
    VR_RECORDING_NEEDS,
    check_observation,
    read_observation,
)
from dexmani_real.teleop.tracking import (
    VR_RECOVERY_SAMPLES,
    StartPoseRejected,
    VRMotionTracker,
)

if TYPE_CHECKING:
    from dexmani_real.data.recorder import EpisodeRecorder

logger = logging.getLogger(__name__)
ANCHOR_STABILITY_RAD = 0.001
ANCHOR_STABLE_SAMPLES = 3


class DaggerRollout(Rollout):
    collection_source = "dagger_intervention"
    recorder: EpisodeRecorder  # DAgger 在接纳控制前必定开启录制。

    def __init__(self, experiment, *, index, episode_cancel_epoch):
        super().__init__(experiment, index=index, episode_cancel_epoch=episode_cancel_epoch)
        self.controller = experiment.controller
        self.arm_standstill = ArmStandstillTracker(self.runtime.arm)
        self.hand_standstill = HandStandstillTracker(self.runtime.hand)
        self.tracking = VRMotionTracker(self.controller.config, control_dt_ns=self.scheduler.dt_ns, hand_enabled=True)
        self.controller.clear()
        self.phase: Literal["POLICY", "TAKEOVER_PENDING", "EXPERT", "RETURN_PENDING"] = "POLICY"
        self.hold_ns: int | None = None  # 本次交接首次发布臂 HOLD 并确认手 HOLD 后的时间。

    def toggle(self):
        if (
            self.finished
            or self.scheduler.started_ns is None
            or self.motion.stop_signal.is_set()
            or self.duration_expired()
        ):
            return
        if self.phase == "POLICY" and self.state != "HOI_HOLD":
            self._clear_policy_context()
            self._begin_takeover(recovering=False)
        elif self.phase == "EXPERT" and not self._expert_lease_expired():
            self.recorder.mark_gap()
            self.controller.clear()
            self._begin_return()
            self._handover_hold(start=True)
            logger.info("交还策略，保持至首条新预测提交。")

    def step_active(self):
        if self.state == "HOI_HOLD" or self.phase == "POLICY" and self.hold_ns is None:
            return super().step_active()
        if self.phase == "EXPERT":
            if self._expert_lease_expired():
                return
        else:
            # 反馈服务快于策略时钟。重复读取同一帧不会增加停稳时长。
            self._handover_hold()
            settled = self._settled_after_hold()
            if self.phase != "TAKEOVER_PENDING":
                self._resume_policy(settled)
                return
        self._step_expert()

    def _resume_policy(self, settled: bool):
        if self.phase == "POLICY" and not settled:
            self._begin_return()
        if self.phase == "RETURN_PENDING":
            idle = self._poll_prediction()
            if self.finished:
                return
            if not settled or not idle:
                self._advance_control_slot()
                return
            self.phase = "POLICY"
            self.state = "RESUMING"
        # 本拍已续期，仍需检查视觉来源和策略窗口。
        self._step_policy()
        if self.state == "RUNNING":
            self.hold_ns = None

    def _step_expert(self):
        if self.hand_hold_ns is None or self.robot.hand_feedback_pending:
            if self.phase == "EXPERT":
                self._begin_takeover(recovering=True)
            else:
                self._reset_anchor()
            self._advance_control_slot()
            return
        skipped = self._advance_control_slot()
        if skipped is None:
            return
        if skipped:
            if self.phase == "EXPERT":
                self.recorder.mark_gap()
            else:
                self._reset_anchor()
        row = read_observation(self.experiment.channels, self.robot, needs=VR_RECORDING_NEEDS)
        if not self._valid_sources(row) or not self._accept_sample(row):
            return
        try:
            self._expert_target(row)
        except (StartPoseRejected, IKReferenceError, HandTargetRejected) as exc:
            self.stop(str(exc))

    def _begin_return(self):
        self._clear_policy_context()
        self.phase = "RETURN_PENDING"

    def _expert_lease_expired(self):
        if self.phase == "EXPERT" and self.scheduler.arm_expired(time.monotonic_ns()):
            self.stop("target_expired")
            return True
        return False

    def _handover_hold(self, *, start=False) -> None:
        # HOI 暂停已经发布过保持。恢复时只重建停稳窗口，不重复写入手部。
        self._refresh_hold(start=start)
        if self.hand_hold_ns is None:
            self.hold_ns = None
        elif start or self.hold_ns is None:
            self.hold_ns = time.monotonic_ns()
            self.arm_standstill.reset()

    def _hold_policy(self, state):
        if state == "HOI_HOLD" and self.hold_ns is not None:
            # 视觉恢复后仍需完成被遮挡打断的人工交接。
            self.phase = "RETURN_PENDING"
            self.hold_ns = None
        super()._hold_policy(state)

    def _begin_takeover(self, *, recovering):
        if self.phase == "EXPERT":
            if self._expert_lease_expired():
                return
            self.recorder.mark_gap()
        # 同一次接管内的 VR 跳变或重连只重建映射，保持续期和告警重试沿用原来的时钟。
        if self.phase != "TAKEOVER_PENDING":
            self._handover_hold(start=self.phase == "EXPERT" or self.state == "RUNNING")
            self.phase = "TAKEOVER_PENDING"
        self.tracking.reset()
        self.vr_epoch = self.experiment.channels.vr_connection_epoch.value
        self.recovery_wrist_times: deque[int] | None = deque(maxlen=VR_RECOVERY_SAMPLES) if recovering else None
        self._reset_anchor()
        logger.info("等待臂手停稳和 VR 锚定。请保持右手可见、手形稳定，提示接管成功后再动作。")

    def _reset_anchor(self):
        self.controller.clear()
        self.anchor_estimate = None
        self.stable_samples = 0
        if self.recovery_wrist_times is not None:
            self.recovery_wrist_times.clear()

    def _settled_after_hold(self):
        row = self.robot.read_state()
        self._require_device_feedback(row)
        return self._observe_standstill(row)

    def _observe_standstill(self, row):
        """用已核对时效的实测快照推进臂、手停稳窗口。"""
        if self.hold_ns is None or self.hand_hold_ns is None:
            return False
        now = time.monotonic_ns()
        arm_settled = (
            int(row.arm["timestamp_ns"][0]) >= self.hold_ns
            and self.arm_standstill.observe(row.arm, observed_ns=now)
        )
        if self.robot.hand_hold_overcurrent:
            return False
        # 针对本帧的查询起点检查 CRC，即使 owner 已在两次轮询之间恢复。
        hand_settled = self.hand_standstill.observe(
            row.hand[0], after_ns=max(self.hand_hold_ns, self.robot.hand_feedback_after_ns), observed_ns=now,
        )
        return arm_settled and hand_settled

    def prepare_command(self, row):
        # step_control 刚核对了本拍的关节反馈，只有停稳的观测能进入交还后的历史。
        if self.hold_ns is not None and not self._observe_standstill(row):
            self._begin_return()
            return None
        prepared = super().prepare_command(row)
        # IK 或动作映射期间 Arm 反馈可以异步更新，首条恢复动作使用最新快照复核。
        if prepared is not None and self.hold_ns is not None and not self._settled_after_hold():
            self._begin_return()
            return None
        return prepared

    def _valid_sources(self, row):
        if not self.control_sources_valid(row):
            return False
        epoch = self.experiment.channels.vr_connection_epoch.value
        if (
            not check_observation(row, self.runtime, VR_NEEDS)
            and row.vr["connection_epoch"] == epoch == self.vr_epoch
        ):
            return True
        if self.phase == "EXPERT" or epoch != self.vr_epoch:
            self._begin_takeover(recovering=True)
        else:
            self.tracking.reset()
            self._reset_anchor()
        return False

    def _accept_sample(self, row):
        motion = self.tracking.update(row, active=self.phase == "EXPERT")
        if motion is None:
            if self.phase == "EXPERT":
                # 重复帧不能续租，最迟在原目标过期前一拍开始保持。
                if self.scheduler.arm_expired(time.monotonic_ns() + self.scheduler.dt_ns):
                    self._begin_takeover(recovering=True)
                else:
                    self.recorder.mark_gap()
            elif self.recovery_wrist_times:
                self._reset_anchor()
            return False
        if motion.jumped:
            self._begin_takeover(recovering=True)
            return False
        if self.phase == "EXPERT":
            return True
        if self.recovery_wrist_times is not None:
            if not motion.new_wrist or motion.pose_repeated:
                self._reset_anchor()
                return False
            self.recovery_wrist_times.append(row.vr["wrist_recv_ts_ns"])
        return motion.new_landmarks

    def _anchor_expert(self, row) -> bool:
        """等待人手参考稳定和臂手停稳，再将当前手势映射到实测姿态。"""
        previous = self.anchor_estimate
        estimate = self.controller.hand_retargeter.anchor_step(
            row.vr["landmarks"],
            previous,
            self.runtime.execution.control_dt_s,
            filter_timestamp_ns=int(row.vr["landmarks_recv_ts_ns"]),
            sequence_id=int(row.vr["landmarks_sequence_id"]),
        )
        if estimate is None:
            self._reset_anchor()
            return False
        self.anchor_estimate = estimate
        stable = (
            previous is not None
            and np.max(np.abs(previous - estimate)) <= ANCHOR_STABILITY_RAD
        )
        self.stable_samples = self.stable_samples + 1 if stable else 0
        # 人手估计可与机械臂减速同时进行；只在两个参考都就绪时锁定锚点。
        if self.stable_samples < ANCHOR_STABLE_SAMPLES or row.vr["recv_ts_ns"] <= self.hold_ns:
            return False
        self._require_device_feedback(row)  # 人手估计可能耗尽本拍的反馈时限。
        if not self._observe_standstill(row):
            return False
        if self.recovery_wrist_times is not None and (
            len(self.recovery_wrist_times) < VR_RECOVERY_SAMPLES
            or not self.arm_standstill.stable_since(self.recovery_wrist_times[0])
        ):
            return False
        self.controller.reset(row, relative_hand_reference=estimate)
        return True

    def _expert_target(self, row):
        taking_over = self.phase == "TAKEOVER_PENDING"
        if taking_over and not self._anchor_expert(row):
            return
        target = self.controller.compute_target(row, control_ns=time.monotonic_ns())
        self.check_motion()
        self.recorder.check_error()
        command = target.command
        settled = True
        if taking_over and command is not None:
            settled = self._settled_after_hold()
        # 首条专家目标需要额外读取停稳反馈；读取完成后再复核租期和 VR 连接。
        if self.duration_expired():
            return
        expires = row.control_timestamp_ns + int(self.controller.config.target_max_age_s * 1e9)
        if time.monotonic_ns() >= expires:
            self.stop("target_expired")
            return
        if self._expert_lease_expired() or not self._valid_sources(row):
            return
        if command is None:
            logger.warning("VR 目标被拒绝，重新锚定：%s", target.reason)
            self._begin_takeover(recovering=True)
            return
        if not settled:
            self._begin_takeover(recovering=self.recovery_wrist_times is not None)
            return
        submission = self._submit_action(command, expires_ns=expires)
        issue = self.recorder.append(row, submission)
        if issue is not None:
            self.stop(issue)
            return
        self.controller.commit(submission, target)
        if taking_over:
            self.hold_ns = None
            self.phase = "EXPERT"
            logger.info("人工控制已接管。")
