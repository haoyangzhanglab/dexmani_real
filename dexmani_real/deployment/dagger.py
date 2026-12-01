"""策略试次中的 VR 人工接管，同一个控制线程拥有设备与录制。"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, replace
from typing import Literal, cast

import numpy as np

from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.control.actions import ActionMapper, StartPoseRejected
from dexmani_real.control.ik import IKReferenceError
from dexmani_real.data.raw import robot_recording_parameters
from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.deployment.rollout import HOLD_REFRESH_S, Rollout
from dexmani_real.deployment.session import TERMINAL_KEYS, PolicySession
from dexmani_real.robot.commands import (
    FeedbackUnavailable,
    HandTargetRejected,
    RobotCommand,
)
from dexmani_real.runtime.observation import (
    RAW_RECORDING_NEEDS,
    ObservationNeeds,
    check_device_feedback,
    check_observation,
    joints_sampled_since,
    read_observation,
)
from dexmani_real.teleop.tracking import VR_RECOVERY_SAMPLES, calibrate_hand, vr_motion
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
        self.controller.clear()
        self.phase: Literal["POLICY", "TAKEOVER_PENDING", "EXPERT", "RETURN_PENDING"] = "POLICY"
        self.return_hold = False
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
        ):
            return
        if self.phase == "POLICY" and self.state == "RUNNING":
            self._clear_policy_context()
            self._begin_takeover(recovering=False)
        elif self.phase == "EXPERT" and not self._expert_lease_expired():
            self._recorder.mark_gap()
            self.controller.clear()
            self._clear_policy_context()
            self.phase = "RETURN_PENDING"
            self.return_hold = True
            self.hold_ns = self._hold()
            logger.info("交还策略，保持至首条新预测提交。")

    def _expert_lease_expired(self):
        if self.phase == "EXPERT" and time.monotonic_ns() >= self.expert_deadline_ns:
            self.stop("target_expired")
            return True
        return False

    def _hold(self):
        now, published = self._submit_arm_hold()
        self.next_hold_ns = now + int(HOLD_REFRESH_S * 1e9)
        return published

    def _refresh_hoi_hold(self):
        if self.state == "HOI_HOLD":
            self.return_hold = False
        if not self.return_hold:
            return super()._refresh_hoi_hold()
        if time.monotonic_ns() >= self.next_hold_ns:
            self._hold()

    def _begin_takeover(self, *, recovering):
        if self.phase == "EXPERT":
            if self._expert_lease_expired():
                return
            self._recorder.mark_gap()
        self.phase = "TAKEOVER_PENDING"
        self.hold_ns = self._hold()
        self.controller.clear()
        self.previous_vr = None
        self.vr_epoch = self.sensors.channels.vr_connection_epoch.value
        self.recovery_remaining = VR_RECOVERY_SAMPLES if recovering else None
        self._reset_settling()
        logger.info("保持当前抓握，等待 VR 和实测位姿建立锚点。")

    def _reset_settling(self):
        self.anchor_estimate = None
        self.stable_samples = 0
        if self.recovery_remaining is not None:
            self.recovery_remaining = VR_RECOVERY_SAMPLES

    def step(self):
        if self.phase == "POLICY":
            super().step()
            if self.state == "RUNNING":
                self.return_hold = False
            return
        if self.finished:
            return
        self.check_motion()
        self._recorder.check_error()
        if self.duration_expired() or self._expert_lease_expired():
            return
        skipped = self._advance_control_slot()
        self.poll_model()
        if self.phase != "EXPERT" and time.monotonic_ns() >= self.next_hold_ns:
            self._hold()
        if skipped is None:
            return
        if self.phase == "RETURN_PENDING":
            if (
                self.model.future is None
                and not self.robot.hand_feedback_pending
                and joints_sampled_since(self.robot.read_state(), self.hold_ns, hand_enabled=True)
            ):
                self.phase = "POLICY"
                self.state = "RESUMING"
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

    def _valid_sources(self, row):
        devices = check_device_feedback(row, self.runtime)
        if devices:
            raise FeedbackUnavailable("; ".join(devices))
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
        if self.phase == "EXPERT":
            if vr["sequence_id"] != previous["sequence_id"]:
                return True
            self._recorder.mark_gap()
            # Do not renew a stale target. Brake before the last command lease runs out.
            if time.monotonic_ns() + self.scheduler.dt_ns >= self.expert_deadline_ns:
                self._begin_takeover(recovering=True)
            return False
        settled = np.max(np.abs(row.arm["qvel"][0])) <= self.runtime.arm.standstill_velocity_tolerance_rad_s
        if (
            not settled
            or not joints_sampled_since(row, self.hold_ns, hand_enabled=True)
            or vr["recv_ts_ns"] <= self.hold_ns
            or (self.recovery_remaining and (not new_wrist or same_hand))
        ):
            self._reset_settling()
            return False
        if self.recovery_remaining:
            self.recovery_remaining -= 1
        return vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]

    def _expert_target(self, row):
        config = self.controller.config
        if self.phase == "TAKEOVER_PENDING":
            previous = self.anchor_estimate
            estimate, _ = self.controller.hand_retargeter.anchor_step(
                row.vr["landmarks"],
                previous,
                self.runtime.execution.control_dt_s,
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
            if self.stable_samples < ANCHOR_STABLE_SAMPLES or self.recovery_remaining:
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
        command = RobotCommand(result.arm_qpos, result.hand_qpos)
        published = self._submit_action(command, expires_ns=expires)
        self.controller.commit(
            command,
            target,
            arm_published_ns=published,
            submit_end_ns=time.monotonic_ns(),
        )
        if self.phase != "EXPERT":
            self.phase = "EXPERT"
            logger.info("人工控制已接管。")
        self.expert_deadline_ns = expires
        issue = self._recorder.append(row, command)
        if issue is not None:
            self.stop(issue)
