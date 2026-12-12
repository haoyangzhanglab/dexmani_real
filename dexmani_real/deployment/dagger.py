"""策略试次中的 VR 人工接管，同一个控制线程拥有设备与录制。"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from dexmani_real.calibration.vr_heading import load_vr_transform
from dexmani_real.control.ik import IKReferenceError, IKSolver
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
from dexmani_real.teleop.vr import VRController

if TYPE_CHECKING:
    from dexmani_real.data.recorder import EpisodeRecorder

logger = logging.getLogger(__name__)
ANCHOR_STABILITY_RAD = 0.001
ANCHOR_STABLE_SAMPLES = 3


def prepare_dagger_controller(runtime, solver, vr_transform_path) -> VRController:
    """人工接管与策略共用控制周期，末端策略同时复用 IK 求解器。"""
    from dexmani_real.teleop.retargeting.solver import HandRetargeter

    config = replace(runtime.teleop, control_hz=1 / runtime.execution.control_dt_s)
    config.validate()
    runtime.vr.validate()
    return VRController(
        solver if solver is not None else IKSolver(runtime),
        HandRetargeter(runtime.hand_retargeting, runtime.hand),
        config,
        load_vr_transform(vr_transform_path),
    )


class DaggerRollout(Rollout):
    collection_source = "dagger_intervention"

    def __init__(self, experiment, *, index, episode_cancel_epoch):
        super().__init__(experiment, index=index, episode_cancel_epoch=episode_cancel_epoch)
        self.controller = experiment.controller
        self.arm_standstill = ArmStandstillTracker(self.runtime.arm)
        self.hand_standstill = HandStandstillTracker(self.runtime.hand)
        self.tracking = VRMotionTracker(self.controller.config, hand_enabled=True)
        self.controller.clear()
        self.phase: Literal["POLICY", "TAKEOVER_PENDING", "EXPERT", "RETURN_PENDING"] = "POLICY"
        self.hold_ns: int | None = None  # 本次交接首次发布臂 HOLD 并确认手 HOLD 后的时间。
        self.expert_deadline_ns: int  # EXPERT 的首条完整提交设置租约。

    @property
    def _recorder(self) -> EpisodeRecorder:
        # prepare() 启动 recorder 后才会接纳控制，直至本段结束一直由 TrialRecording 持有。
        return cast("EpisodeRecorder", self.recording.recorder)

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
            self._recorder.mark_gap()
            self.controller.clear()
            self._begin_return()
            self._handover_hold(start=True)
            logger.info("交还策略，保持至首条新预测提交。")

    def step_active(self):
        if self.state == "HOI_HOLD" or (self.phase == "POLICY" and self.hold_ns is None):
            return super().step_active()
        if self._expert_lease_expired():
            return
        if self.phase != "EXPERT":
            self._handover_hold(start=self.hold_ns is None and self.hand_hold_ns is not None)
            # 反馈服务可快于策略时钟；等待时也观察缓存，但同一来源时间不会增加停稳时长。
            settled = self._settled_after_hold(self.robot.read_state())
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
            if self.phase == "POLICY":
                super().step_active()
                if self.state == "RUNNING":
                    self.hold_ns = None
                return
        if self.hand_hold_ns is None or self.robot.hand_feedback_pending:
            if self.phase == "EXPERT":
                self._begin_takeover(recovering=True)
            else:
                self._reset_settling()
            self._advance_control_slot()
            return
        skipped = self._advance_control_slot()
        if skipped is None:
            return
        if skipped:
            if self.phase == "EXPERT":
                self._recorder.mark_gap()
            else:
                self._reset_settling()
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
        if self.phase == "EXPERT" and time.monotonic_ns() >= self.expert_deadline_ns:
            self.stop("target_expired")
            return True
        return False

    def _handover_hold(self, *, start: bool) -> None:
        first_hold = start or self.hold_ns is None or self.hand_hold_ns is None
        self._refresh_hold(start=start)
        if self.hand_hold_ns is None:
            self.hold_ns = None
        elif first_hold:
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
            self._recorder.mark_gap()
        self.phase = "TAKEOVER_PENDING"
        self._handover_hold(start=True)
        self.tracking.reset()
        self.vr_epoch = self.experiment.channels.vr_connection_epoch.value
        self.recovery_wrist_times: deque[int] | None = deque(maxlen=VR_RECOVERY_SAMPLES) if recovering else None
        self._reset_settling()
        logger.info("已请求接管，等待臂手保持、停稳和 VR 锚定。")

    def _reset_settling(self):
        self.controller.clear()
        self.anchor_estimate = None
        self.stable_samples = 0
        if self.recovery_wrist_times is not None:
            self.recovery_wrist_times.clear()

    def _settled_after_hold(self, row):
        self._require_device_feedback(row)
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
        # 交还策略后，进入模型历史和发出第一条新动作都要求停稳。
        if self.hold_ns is not None and not self._settled_after_hold(row):
            self._begin_return()
            return None
        prepared = super().prepare_command(row)
        # IK 或动作映射期间 Arm 反馈可以异步更新，首条恢复动作使用最新快照复核。
        if prepared is not None and self.hold_ns is not None and not self._settled_after_hold(self.robot.read_state()):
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
            self._reset_settling()
        return False

    def _accept_sample(self, row):
        vr, previous = row.vr, self.tracking.previous
        motion = self.tracking.update(row, self.scheduler.dt_ns)
        if previous is None:
            return False
        if motion is None:
            if self.phase == "EXPERT":
                self._recorder.mark_gap()
                # 重复帧不能续租，最迟在原目标过期前一拍开始保持。
                if time.monotonic_ns() + self.scheduler.dt_ns >= self.expert_deadline_ns:
                    self._begin_takeover(recovering=True)
            elif self.recovery_wrist_times is not None:
                self._reset_settling()
            return False
        new_wrist, same_hand, jumped = motion
        if jumped:
            self._begin_takeover(recovering=True)
            return False
        if self.phase == "EXPERT":
            self.tracking.check_repeat(row, same_hand)
            return True
        if self.recovery_wrist_times is not None:
            if not new_wrist or same_hand:
                self._reset_settling()
                return False
            self.recovery_wrist_times.append(vr["wrist_recv_ts_ns"])
        return vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]

    def _expert_target(self, row):
        config = self.controller.config
        taking_over = self.phase == "TAKEOVER_PENDING"
        if taking_over:
            previous = self.anchor_estimate
            estimate = self.controller.hand_retargeter.anchor_step(
                row.vr["landmarks"],
                previous,
                self.runtime.execution.control_dt_s,
                filter_timestamp_ns=int(row.vr["landmarks_recv_ts_ns"]),
                sequence_id=int(row.vr["landmarks_sequence_id"]),
            )
            if estimate is None:
                self._reset_settling()
                return
            self.anchor_estimate = estimate
            stable = (
                previous is not None
                and np.max(np.abs(previous - estimate)) <= ANCHOR_STABILITY_RAD
            )
            self.stable_samples = self.stable_samples + 1 if stable else 0
            # 人手估计可与机械臂减速同时进行；只在两个参考都就绪时锁定锚点。
            if (
                self.stable_samples < ANCHOR_STABLE_SAMPLES
                or row.vr["recv_ts_ns"] <= self.hold_ns
                or not self._settled_after_hold(row)
            ):
                return
            if self.recovery_wrist_times is not None and (
                len(self.recovery_wrist_times) < VR_RECOVERY_SAMPLES
                or not self.arm_standstill.stable_since(self.recovery_wrist_times[0])
            ):
                return
            self.controller.reset(row, relative_hand_reference=estimate)
        target = self.controller.compute_target(
            row,
            control_ns=time.monotonic_ns(),
            on_secondary_interrupt=self.motion.request_emergency_stop,
        )
        self.check_motion()
        self._recorder.check_error()
        command = target.command
        settled = True
        if taking_over and command is not None:
            settled = self._settled_after_hold(self.robot.read_state())
        # 首条专家目标需要额外读取停稳反馈；读取完成后再复核租期和 VR 连接。
        if self.duration_expired():
            return
        expires = row.control_timestamp_ns + int(config.target_max_age_s * 1e9)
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
        issue = self._recorder.append(row, submission)
        if issue is not None:
            self.stop(issue)
            return
        self.controller.commit(submission, target)
        if taking_over:
            self.hold_ns = None
            self.phase = "EXPERT"
            self.tracking.repeat_since_ns = row.control_timestamp_ns
            logger.info("人工控制已接管。")
        self.expert_deadline_ns = expires
