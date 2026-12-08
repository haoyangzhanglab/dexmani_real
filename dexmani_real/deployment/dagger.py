"""策略试次中的 VR 人工接管，同一个控制线程拥有设备与录制。"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import asdict, replace
from typing import Literal, cast

import numpy as np

from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.control.actions import ActionMapper, StartPoseRejected
from dexmani_real.control.ik import IKReferenceError
from dexmani_real.data.raw import robot_recording_parameters
from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.deployment.rollout import HOLD_REFRESH_S, Rollout
from dexmani_real.deployment.session import PolicySession
from dexmani_real.robot.commands import (
    FeedbackUnavailable,
    HandTargetRejected,
    RobotCommand,
)
from dexmani_real.robot.xarm7.standstill import ArmStandstillTracker
from dexmani_real.runtime.keyboard import TERMINAL_KEYS
from dexmani_real.runtime.observation import (
    RAW_RECORDING_NEEDS,
    ObservationNeeds,
    check_observation,
    joints_sampled_since,
    read_observation,
)
from dexmani_real.teleop.tracking import (
    VR_RECOVERY_SAMPLES,
    VRPoseRepeatMonitor,
    calibrate_hand,
    vr_motion,
)
from dexmani_real.teleop.vr import VRController
from dexmani_real.utils.vr_heading import load_vr_transform

logger = logging.getLogger(__name__)
EXPERT_NEEDS = replace(RAW_RECORDING_NEEDS, vr=True)
VR_NEEDS = ObservationNeeds(vr=True)
ANCHOR_STABILITY_RAD = 0.001
ANCHOR_STABLE_SAMPLES = 3


class DaggerPolicySession(PolicySession):
    episode: DaggerRollout | None

    def __init__(self, runtime, policy, *, vr_transform_path=VR_TRANSFORM_PATH, **kwargs):
        kwargs["record_raw"] = True
        super().__init__(runtime, policy, **kwargs)
        self.vr_transform_path = vr_transform_path

    def _create_sensor_channels(self, ctx, **kwargs):
        return super()._create_sensor_channels(ctx, vr=True, **kwargs)

    def _create_rollout(self, *args, **kwargs):
        return DaggerRollout(*args, controller=self.controller, **kwargs)

    def prepare_resources(self):
        from dexmani_real.teleop.retargeting.solver import HandRetargeter

        super().prepare_resources()
        runtime = self.runtime
        dt = runtime.execution.control_dt_s
        config = replace(runtime.teleop, control_hz=1 / dt)
        config.validate()
        runtime.vr.validate()
        mapper = (
            self.action_mapper
            if self.info.action_mode == "eef"
            else ActionMapper.for_mode(
                "eef",
                arm=runtime.arm,
                hand=runtime.hand,
                motion=runtime.motion,
                environment=runtime.environment,
            )
        )
        self.controller = VRController(
            mapper,
            HandRetargeter(runtime.hand_retargeting, runtime.hand),
            config,
            load_vr_transform(self.vr_transform_path),
        )

    def start_devices(self):
        super().start_devices()
        robot = self.robot
        assert robot is not None  # 父类已完成设备连接和停稳。

        def may_start():
            robot.service_idle()
            return self.startup_allowed()

        self.sensors.start_vr(self.process_context, self.runtime.vr, hand_enabled=True, may_start=may_start)
        calibrate_hand(self.controller.hand_retargeter, self.sensors.channels,
                       self.controller.config.vr_stale_threshold_s, may_start)
        self.check_startup()
        self.effective_parameters.update(robot_recording_parameters(self.runtime, action_mode="eef"))
        self.effective_parameters.update(self.controller.recording_parameters(), vr=asdict(self.runtime.vr))
        logger.info("V 切换策略/人工控制；只录制人工干预。")

    def handle_command_batch(self, signals):
        operation = super().handle_command_batch(signals)
        if "v" in signals and TERMINAL_KEYS.isdisjoint(signals) and self.episode is not None:
            self.episode.toggle()
        return operation


class DaggerRollout(Rollout):
    collection_source = "dagger_intervention"
    record_policy_rows = False

    def __init__(self, *args, controller, **kwargs):
        super().__init__(*args, **kwargs)
        self.controller = controller
        self.arm_standstill = ArmStandstillTracker(self.runtime.arm)
        self.pose_repeat = VRPoseRepeatMonitor(controller.config.vr_stale_threshold_s)
        self.controller.clear()
        self.phase: Literal["POLICY", "TAKEOVER_PENDING", "EXPERT", "RETURN_PENDING"] = "POLICY"
        self.hold_ns: int | None = None  # 本次交接首次发布臂 HOLD 并确认手 HOLD 后的时间。
        self.expert_deadline_ns: int  # EXPERT 的首条完整提交设置租约。

    @property
    def _recorder(self) -> EpisodeRecorder:
        # prepare() 启动 recorder 后才会接纳控制，直至本段结束一直由 TrialRecording 持有。
        return cast(EpisodeRecorder, self.recording.recorder)

    def toggle(self):
        if (
            self.finished
            or self.scheduler.started_ns is None
            or self.runtime_state.motion.stop_signal.is_set()
            or self.duration_expired()
        ):
            return
        if self.phase == "POLICY" and self.state in ("RUNNING", "RESUMING"):
            self.retired_deadline_ns = None  # 人工接管结束策略等待，旧结果仍由 worker 回收。
            self._clear_policy_context()
            self._begin_takeover(recovering=False)
        elif self.phase == "EXPERT" and not self._expert_lease_expired():
            self._recorder.mark_gap()
            self.controller.clear()
            self._begin_return()
            logger.info("交还策略，保持至首条新预测提交。")

    def _begin_return(self):
        self._clear_policy_context()
        self.phase = "RETURN_PENDING"
        self._hold()

    def _expert_lease_expired(self):
        if self.phase == "EXPERT" and time.monotonic_ns() >= self.expert_deadline_ns:
            self.stop("target_expired")
            return True
        return False

    def _hold(self, *, reset_settling: bool = True) -> None:
        published_ns = self._submit_arm_hold()
        if not self.robot.hold_hand(check_abort=self.check_motion):
            raise FeedbackUnavailable("XHand position hold not confirmed")
        self.hand_hold_pending = False
        if reset_settling:
            self.hold_ns = time.monotonic_ns()
            self.arm_standstill.reset()
        self.next_hold_ns = published_ns + int(HOLD_REFRESH_S * 1e9)

    def _enter_hoi_hold(self):
        if self.hold_ns is not None:
            # 视觉恢复后仍需完成被遮挡打断的人工交接。
            self.phase = "RETURN_PENDING"
            self.hold_ns = None
        super()._enter_hoi_hold()

    def _refresh_hold(self) -> None:
        if self.hold_ns is None:
            super()._refresh_hold()
        elif time.monotonic_ns() >= self.next_hold_ns:
            self._hold(reset_settling=False)

    def _begin_takeover(self, *, recovering):
        if self.phase == "EXPERT":
            if self._expert_lease_expired():
                return
            self._recorder.mark_gap()
        self.phase = "TAKEOVER_PENDING"
        self._hold()
        self.previous_vr = None
        self.vr_epoch = self.sensors.channels.vr_connection_epoch.value
        self.recovery_wrist_times: deque[int] | None = deque(maxlen=VR_RECOVERY_SAMPLES) if recovering else None
        self._reset_settling()
        logger.info("已提交臂手位置保持，等待停稳和 VR 锚定。")

    def _reset_settling(self):
        self.controller.clear()
        self.anchor_estimate = None
        self.stable_samples = 0
        if self.recovery_wrist_times is not None:
            self.recovery_wrist_times.clear()

    def step(self):
        if self.state == "HOI_HOLD" or (self.phase == "POLICY" and self.hold_ns is None):
            return super().step()
        if self.finished:
            return
        self.check_motion()
        self._recorder.check_error()
        if self.duration_expired() or self._expert_lease_expired():
            return
        if self.phase != "EXPERT":
            if self.hold_ns is None:
                self._hold()
            else:
                self._refresh_hold()
            # 反馈服务可快于策略时钟；等待时也观察缓存，但同一来源时间不会增加停稳时长。
            state = self.robot.read_state()
            self._require_device_feedback(state)
            settled = self._settled_after_hold(state)
            if self.phase == "POLICY" and not settled:
                self._begin_return()
            if self.phase == "RETURN_PENDING":
                self.poll_model()
                if not settled or self.model.future is not None:
                    self._advance_control_slot()
                    return
                self.phase = "POLICY"
                self.state = "RESUMING"
            if self.phase == "POLICY":
                super().step()
                if self.state == "RUNNING":
                    self.hold_ns = None
                return
        skipped = self._advance_control_slot()
        self.poll_model()
        if skipped is None:
            return
        if self.robot.hand_feedback_pending:
            if self.phase == "EXPERT":
                self._begin_takeover(recovering=True)
            else:
                self._reset_settling()
            return
        if skipped:
            if self.phase == "EXPERT":
                self._recorder.mark_gap()
            else:
                self._reset_settling()
        row = read_observation(self.sensors.channels, self.robot, needs=EXPERT_NEEDS)
        if self._valid_sources(row) and self._accept_sample(row):
            try:
                self._expert_target(row)
            except (StartPoseRejected, IKReferenceError, HandTargetRejected) as exc:
                self.stop(str(exc))

    def _settled_after_hold(self, row):
        if not joints_sampled_since(row, self.hold_ns, hand_enabled=True):
            return False
        settled = self.arm_standstill.observe(row.arm, observed_ns=time.monotonic_ns())
        return settled and not self.robot.hand_feedback_pending

    def _resume_ready(self, row):
        if self._settled_after_hold(row):
            return True
        self._begin_return()
        return False

    def update_history(self, row):
        if self.hold_ns is not None and not self._resume_ready(row):
            return False
        return super().update_history(row)

    def prepare_command(self, action, row):
        prepared = super().prepare_command(action, row)
        if prepared is not None and self.hold_ns is not None:
            # IK 或动作映射期间 Arm 反馈可以异步更新，首条恢复动作使用最新快照复核。
            state = self.robot.read_state()
            self._require_device_feedback(state)
            if not self._resume_ready(state):
                return None
        return prepared

    def _valid_sources(self, row):
        self._require_device_feedback(row)
        issues = check_observation(row, self.runtime, RAW_RECORDING_NEEDS)
        if issues:
            self.stop("; ".join(issues))
            return False
        epoch = self.sensors.channels.vr_connection_epoch.value
        if (
            not check_observation(row, self.runtime, VR_NEEDS)
            and row.vr["connection_epoch"] == epoch == self.vr_epoch
        ):
            return True
        if self.phase == "EXPERT" or epoch != self.vr_epoch:
            self._begin_takeover(recovering=True)
        else:
            self.previous_vr = None
            self._reset_settling()
        return False

    def _accept_sample(self, row):
        vr, previous = row.vr, self.previous_vr
        self.previous_vr = vr
        if previous is None:
            self.wrist_control_ns = row.control_timestamp_ns
            return False
        new_wrist, same_hand, jumped = vr_motion(
            previous,
            vr,
            row.control_timestamp_ns,
            hand_enabled=True,
            config=self.controller.config,
            wrist_control_ns=self.wrist_control_ns,
            control_dt_ns=self.scheduler.dt_ns,
        )
        if new_wrist:
            self.wrist_control_ns = row.control_timestamp_ns
        if jumped:
            self._begin_takeover(recovering=True)
            return False
        new_sample = vr["sequence_id"] != previous["sequence_id"]
        if self.phase == "EXPERT":
            if new_sample:
                self.pose_repeat.observe(same_hand, row.control_timestamp_ns, vr["sequence_id"])
                return True
            self._recorder.mark_gap()
            # Do not renew a stale target. Brake before the last command lease runs out.
            if time.monotonic_ns() + self.scheduler.dt_ns >= self.expert_deadline_ns:
                self._begin_takeover(recovering=True)
            return False
        if self.recovery_wrist_times is not None:
            if not new_wrist or same_hand:
                self._reset_settling()
                return False
            self.recovery_wrist_times.append(vr["wrist_recv_ts_ns"])
        return vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]

    def _expert_target(self, row):
        config = self.controller.config
        if self.phase == "TAKEOVER_PENDING":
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
            on_secondary_interrupt=self.runtime_state.motion.request_emergency_stop,
        )
        self.check_motion()
        self._recorder.check_error()
        if self.duration_expired():
            return
        expires = row.control_timestamp_ns + int(config.target_max_age_s * 1e9)
        if time.monotonic_ns() >= expires:
            self.stop("target_expired")
            return
        if self._expert_lease_expired() or not self._valid_sources(row):
            return
        result = target.action
        if result.arm_qpos is None:
            logger.warning("VR 目标被拒绝，重新锚定：%s", result.rejection_reason)
            self._begin_takeover(recovering=True)
            return
        if self.phase == "TAKEOVER_PENDING":
            state = self.robot.read_state()
            self._require_device_feedback(state)
            if not self._settled_after_hold(state):
                self._begin_takeover(recovering=self.recovery_wrist_times is not None)
                return
        command = RobotCommand(result.arm_qpos, result.hand_qpos)
        published = self._submit_action(command, expires_ns=expires)
        submit_end_ns = time.monotonic_ns()
        issue = self._recorder.append(row, command)
        if issue is not None:
            self.stop(issue)
            return
        self.controller.commit(
            command,
            target,
            arm_published_ns=published,
            submit_end_ns=submit_end_ns,
        )
        if self.phase != "EXPERT":
            self.hold_ns = None
            self.phase = "EXPERT"
            self.pose_repeat.reset(row.control_timestamp_ns)
            logger.info("人工控制已接管。")
        self.expert_deadline_ns = expires
