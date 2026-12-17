"""遥操作控制循环与单段示教录制。"""

import logging
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from dexmani_real.control.ik import IKReferenceError
from dexmani_real.devices.commands import (
    ARM_HOLD,
    CommandExpired,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    OperationCancelled,
)
from dexmani_real.runtime import observation as obs
from dexmani_real.runtime.episode import EndReason, Episode
from dexmani_real.teleop.teleoperator import StartPoseRejected
from dexmani_real.teleop.tracker import VR_RECOVERY_SAMPLES, VRMotionTracker, VRUpdate
from dexmani_real.utils.timing import next_tick_ns

logger = logging.getLogger(__name__)
TICK_REJECTIONS = (StartPoseRejected, IKReferenceError, FeedbackUnavailable, CommandExpired, HandCommandUnconfirmed)


@dataclass
class TrackingPause:
    """保持确认后，才开始累计连续、稳定的新腕部样本。"""

    confirmed_ns: int | None = None
    resume_after_ns: int | None = None
    stable_samples: int = 0
    hand_target: np.ndarray | None = None

    def ready(self, row: obs.Observation, motion: VRUpdate | None, runtime) -> bool:
        # 保持确认后，VR 必须更新，关节反馈允许与确认同刻。
        if self.confirmed_ns is None or self.resume_after_ns is None:
            return False
        since = max(self.confirmed_ns, self.resume_after_ns)
        stable = (
            motion == "fresh"
            and row.vr is not None
            and int(row.vr["recv_ts_ns"]) > since
            and runtime.arm.within_standstill_speed(row.arm["qvel"][0])
            and row.sampled_since(since, hand_enabled=runtime.hand.enabled)
        )
        self.stable_samples = self.stable_samples + 1 if stable else 0
        return self.stable_samples >= VR_RECOVERY_SAMPLES


class TeleopEpisode(Episode):
    """一次 B 开始的示教。腕部基准、暂停计数与目标期限均不跨轮。"""

    collection_source = "teleop"
    duration_detail = "max_record_duration"

    def __init__(self, session, epoch: int):
        super().__init__(session, epoch)
        self.channels = session.sensors.channels
        self.vr_epoch = self.channels.vr_connection_epoch.value
        self.tracking = VRMotionTracker(self.teleoperator)
        self.pause: TrackingPause | None = None
        self.hold_reason: str | None = None

    def run_control(self):
        """按控制频率采样，拍间继续处理停止和手部反馈中断。"""
        self.prepare()
        motion = self.motion
        next_control_ns = None
        while not self.finished:
            self.poll_control(next_control_ns)
            now_ns = time.monotonic_ns()
            if self.finished or self.duration_expired(now_ns) or motion.stop_signal.is_set():
                continue
            planned_ns = now_ns if next_control_ns is None else next_control_ns
            if now_ns >= planned_ns:
                next_control_ns = next_tick_ns(planned_ns, self.teleoperator.period_ns, now_ns)
            try:
                self.run_control_tick(now_ns, planned_ns)
            except TICK_REJECTIONS as exc:
                self.stop(str(exc))
            except OperationCancelled as exc:
                # 先传播设备故障，再处理已入队的停止意图。
                self.robot.check_health()
                if not self.session.poll_operator() and motion.accepts_operations:
                    self.stop(self.robot.arm.stop_reason or f"control_interrupted: {exc}")

    def prepare(self) -> None:
        try:
            if self.preparation_interrupted():
                return

            self.robot.stop()
            # 各来源先于 writer 就绪；等待与资源初始化期间设备保持停止。
            if self.wait_for_observation() is None:
                return
            started = self.begin_control(
                self.session.task_name,
                control_hz=self.runtime.teleop.control_hz,
                poll_operator=self.preparation_interrupted,
            )
            if started is None and not self.finished and not self.preparation_interrupted():
                self.stop("begin_unavailable")
        except OperationCancelled as exc:
            if self.preparation_interrupted():
                return
            if not isinstance(exc, FeedbackUnavailable):
                raise
            self.stop(str(exc))

    def run_control_tick(self, now_ns: int, planned_ns: int):
        """到拍时采样。腕姿跳变立即制动，恢复须等连续新帧，重复帧不延长旧目标。"""
        if (sample := self._tracking_observation(now_ns, planned_ns)) is None:
            return
        row, motion = sample
        if motion == "jump":
            first_jump = self.pause is None
            self.pause_tracking("wrist_jump")
            self.send_hold(self.command_deadline(row.control_timestamp_ns), brake=first_jump)
            return
        if self.pause is not None:
            if not self.pause.ready(row, motion, self.runtime):
                self.send_hold(self.command_deadline(row.control_timestamp_ns))
                return
        elif motion is None:
            if self.targets.expired(time.monotonic_ns() + self.teleoperator.period_ns):
                self.pause_tracking("tracking_lost")
                self.send_hold(self.command_deadline(row.control_timestamp_ns))
            elif self.targets.expires_ns is not None:
                self.mark_gap()
            return
        self.track(row)

    def track(self, row: obs.Observation):
        """从新 VR 观测求解目标，计算结束后复核来源。只有完整的跟踪提交写入 Raw。"""
        previous = self.targets.last
        hand_target = self.pause.hand_target if self.pause is not None else None
        target = self.teleoperator.get_action(row, control_ns=time.monotonic_ns(), hand_target=hand_target)
        self.check_recording()
        if issue := self.observation_issue(row):
            raise FeedbackUnavailable(f"control_sources: {issue}")
        deadline = self.command_deadline(row.control_timestamp_ns, row.vr)
        if deadline is None:
            return

        command = target.command
        if target.reason != self.hold_reason:
            logger.info("Teleop %s", f"保持/等待：{target.reason}" if command is None else "恢复有效目标")
            self.hold_reason = target.reason
        if command is None:
            # 仅普通跟踪拒解时可重新提交旧目标，仍然沿用原租期。
            if self.pause is not None or previous is None:
                self.teleoperator.clear()
                if previous is not None:
                    self.send_hold(deadline)
                return
            command, deadline = previous.command, previous.arm_expires_ns
        submission = self.submit_target(command, deadline)
        if not self.commit_teleop_action(row, submission, target):
            return
        if self.pause is not None:
            self.pause = None
            logger.info("VR 跟踪恢复，已按实测位姿重新锚定。")
        elif previous is None:
            self.session.audio.play("begin")

    def send_hold(self, deadline_ns: int | None, *, brake: bool = False):
        if deadline_ns is None:
            return
        # 首次腕姿跳变立即制动。仅手部反馈中断时，不为尚未跟随的臂发布目标。
        hand_deadline_ns = deadline_ns
        if brake or self.targets.expires_ns is not None:
            # 臂已发布新目标，配对的手部保持仍须在本次提交的原期限内确认。
            hand_deadline_ns = self.submit_target(ARM_HOLD, deadline_ns).expires_ns
        # 机械臂持续续租；手部只在没有可沿用的指令时确认一次位置保持。
        assert self.pause is not None
        if self.pause.confirmed_ns is not None:
            return
        if self.runtime.hand.enabled and self.pause.hand_target is None:
            if self.robot.hand_feedback_pending:
                return
            result = self.robot.hold_hand(deadline_ns=hand_deadline_ns, check_abort=self.robot.check_motion_allowed)
            if result.status == "unconfirmed":
                raise FeedbackUnavailable("XHand position hold not confirmed")
            if result.status == "overcurrent":
                self.stop("hand_hold_overcurrent")
                return
            self.pause.confirmed_ns = result.confirmed_ns
        else:
            self.pause.confirmed_ns = time.monotonic_ns()

    def command_deadline(self, control_ns: int, vr: dict | None = None) -> int | None:
        """跟踪和保持在提交前都要检查取消、连接和新旧目标的时限。"""
        if not self.motion.streaming_allowed(self.epoch):
            raise OperationCancelled("teleop cancelled before submission")
        now = time.monotonic_ns()
        if self.duration_expired(now) or not self.check_vr_connection():
            return None
        return self.vr_deadline(control_ns, vr)

    def _tracking_observation(self, now_ns: int, planned_ns: int) -> tuple[obs.Observation, VRUpdate | None] | None:
        """拍间只处理新的手部中断。到拍后即使 VR 未更新，仍可用本拍观测处理保持。"""
        pending = self.robot.hand_feedback_pending
        waiting = self.pause is not None and self.pause.confirmed_ns is None
        if now_ns < planned_ns and (not pending or waiting):
            return None
        if now_ns >= planned_ns + self.teleoperator.period_ns:
            if self.pause is not None:
                self.pause.stable_samples = 0
            elif not pending:
                self.mark_gap()
        if self.targets.expired(now_ns):
            self.stop("target_expired")
            return None
        if pending:
            if not waiting:
                self.pause_tracking("hand_feedback")
            if self.targets.expires_ns is not None:
                self.send_hold(self.command_deadline(now_ns))
            return None

        row = obs.read_vr_observation(self.channels, self.robot)
        issue = self.observation_issue(row)
        # 读取快照期间可能已断线，更新腕部基准前复核连接。
        if not self.check_vr_connection():
            return None
        if issue and (self.pause is None or issue not in ("vr_stale", "vr_unavailable")):
            self.stop(f"control_sources: {issue}")
            return None
        motion = None if waiting or issue else self.tracking.update(row)
        return row, motion

    def pause_tracking(self, reason: Literal["wrist_jump", "tracking_lost", "hand_feedback"]):
        if self.pause is None:
            self.teleoperator.clear()
            self.mark_gap()
            self.pause = TrackingPause(resume_after_ns=time.monotonic_ns())
            # 臂制动会替换最近提交。仅腕姿突变时保留原来的抓握目标。
            if reason == "wrist_jump" and self.targets.last is not None:
                self.pause.hand_target = self.targets.last.command.hand_qpos
        if reason != "hand_feedback" and self.pause.resume_after_ns is not None:
            self.pause.resume_after_ns = None
            logger.warning("VR 追踪中断，确认恢复后按 V 重新跟随，按 S 结束本轮。")
        self.pause.stable_samples = 0
        if reason != "wrist_jump":
            self.pause.hand_target = None
            self.tracking.reset()
            self.pause.confirmed_ns = None

    def resume_tracking(self):
        if self.pause is not None and self.pause.resume_after_ns is None and not self.finished:
            self.tracking.reset()
            self.pause.resume_after_ns = time.monotonic_ns()
            logger.info("等待新的 VR 样本与臂手反馈。")

    def observation_issue(self, row: obs.Observation) -> str | None:
        runtime = self.runtime
        now = time.monotonic_ns()
        issue = row.feedback_issue(runtime.arm, runtime.hand, now_ns=now)
        if issue is None and self.channels.camera is not None:
            issue = obs.camera_issue(row.camera, runtime.camera, now_ns=now)
        return issue or obs.vr_issue(row, runtime, epoch=self.vr_epoch, now_ns=now)

    def check_vr_connection(self) -> bool:
        if self.channels.vr_connection_epoch.value == self.vr_epoch:
            return True
        self.stop("vr_disconnected")
        return False

    def preparation_interrupted(self) -> bool:
        self.robot.check_health()
        self.session.poll_operator()
        if not self.finished and not self.motion.operation_current(self.epoch):
            self.stop("preparation_cancelled")
        return self.finished or not self.check_vr_connection()

    def initial_observation(self, after_ns, *, include_payloads):
        if self.preparation_interrupted():
            return None
        row = obs.read_vr_observation(self.channels, self.robot, include_payloads=include_payloads)
        self.robot.service_feedback(row)
        if issue := self.observation_issue(row):
            issue = f"initial_observation_unavailable: {issue}"
        else:
            issue = obs.initial_joint_issue(row, self.robot, after_ns)
        return None if self.preparation_interrupted() else (row, issue)

    def poll_control(self, next_control_ns: int | None):
        """等待下一拍前先服务设备。按键等待期间也可能发生取消或 VR 重连。"""
        motion = self.motion
        if not motion.estop_request and not self.check_vr_connection():
            return
        try:
            self.robot.service_feedback()
        except FeedbackUnavailable as exc:
            self.stop(str(exc))
            return
        if motion.estop_request:
            self.stop("estop", reason="estop")
        if self.finished:
            return
        self.check_recording()

        timeout = 0.0 if motion.stop_signal.is_set() else 0.005
        if next_control_ns is not None:
            timeout = min(timeout, max(0.0, (next_control_ns - time.monotonic_ns()) / 1e9))
        events, stopped = self.session.keyboard.poll(timeout=timeout)
        self.session.poll_operator(events)
        if self.finished:
            return
        if motion.cancel_epoch != self.epoch:
            self.stop("operator_cancelled")
        elif stopped:
            self.robot.check_health()
            self.stop(self.robot.arm.stop_reason or "executor_stopped_unknown")
        elif motion.quit_requested:
            self.stop("interrupted", reason="quit")
        else:
            self.check_vr_connection()

    def stop(self, detail: str, *, reason: EndReason = "cancelled"):
        """立即停止。已有的结束原因仅在后续发生错误时升级为失败。"""
        self.motion.stop_signal.set()
        if self.finished and (reason != "failed" or self.reason == "failed"):
            return
        self.reason = reason
        logger.info("请求结束本段：%s（%s）。", reason, detail)
