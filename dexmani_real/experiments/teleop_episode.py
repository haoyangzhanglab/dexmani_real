"""遥操作控制循环与单段示教录制。"""

import logging
import time
from typing import Literal

from dexmani_real.control.ik import IKReferenceError
from dexmani_real.devices import commands
from dexmani_real.devices.state import RobotState
from dexmani_real.experiments.vr import submit_vr_target, wait_for_pair
from dexmani_real.runtime import observation as obs
from dexmani_real.runtime.episode import EndReason, Episode
from dexmani_real.teleop.follow import VRFollower
from dexmani_real.teleop.recovery import VRRecovery
from dexmani_real.teleop.teleoperator import TeleopAction
from dexmani_real.teleop.wrist import StartPoseRejected
from dexmani_real.utils.timing import next_tick_ns

logger = logging.getLogger(__name__)
TICK_REJECTIONS = (
    StartPoseRejected,
    IKReferenceError,
    commands.FeedbackUnavailable,
    commands.CommandExpired,
    commands.HandCommandUnconfirmed,
)


class TeleopEpisode(Episode):
    """一次 B 开始的示教。腕部基准、暂停计数与目标期限均不跨轮。"""

    collection_source = "teleop"
    duration_detail = "max_record_duration"

    def __init__(self, session, epoch: int):
        super().__init__(session, epoch)
        assert self.channels is not None
        self.vr = VRFollower(self.teleoperator, self.channels)
        self.pause: VRRecovery | None = None
        self.clutch_requested = False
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
            due = now_ns >= planned_ns
            if due:
                period = self.teleoperator.period_ns
                next_control_ns = next_tick_ns(planned_ns, period, now_ns)
                broken = self.open_tick(next_control_ns - period, "PAUSED" if self.pause else "TELEOP")
                if broken and self.pause is not None:
                    self.pause.window.reset()
            try:
                self.run_control_tick(now_ns, due=due)
            except TICK_REJECTIONS as exc:
                self.stop(str(exc))
            except commands.OperationCancelled as exc:
                # 先传播设备故障，再处理已入队的停止意图。
                self.robot.check_health()
                if not self.session.poll_operator() and motion.accepts_operations:
                    self.stop(self.robot.stop_reason or f"control_interrupted: {exc}")

    def prepare(self) -> None:
        try:
            if self.preparation_interrupted():
                return

            self.robot.stop(mode="standby")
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
        except commands.OperationCancelled as exc:
            if self.preparation_interrupted():
                return
            if not isinstance(exc, commands.FeedbackUnavailable):
                raise
            self.stop(str(exc))

    def _apply_clutch(self) -> bool:
        """在控制线程制动。即使尚未到下一拍，也不能继续跟随或重发旧目标。"""
        if not self.clutch_requested:
            return False
        self.clutch_requested = False
        if self.pause is not None and self.pause.requested_ns is None:
            return False
        self.pause_tracking("clutch", time.monotonic_ns())
        return True

    def run_control_tick(self, now_ns: int, *, due: bool):
        """拍间响应离合和反馈中断。到拍只读一次传感器，重复包不续租。"""
        if self._apply_clutch():
            if due:
                self.skip("clutch")
            return
        pause = self.pause
        waiting = pause is not None and pause.confirmed_ns is None
        interrupted = self.hand_interrupted(pause.confirmed_ns if pause else None)
        must_pause = interrupted and not waiting
        if not due and not must_pause:
            return
        if self.target_expired(now_ns):
            return
        if must_pause:
            self.pause_tracking("hand_feedback", now_ns)
            if not due or self.finished:
                return
            pause = self.pause
        row = obs.read_vr_observation(self.channels, self.robot, tick=self.tick)
        issue = self.observation_issue(row)
        if not self.check_vr_connection():
            return
        if issue and (pause is None or issue not in ("vr_stale", "vr_unavailable")):
            self.stop(f"control_sources: {issue}")
            return
        control_ns = row.control_timestamp_ns
        decision = self.vr.follow(row, pause, unavailable=bool(issue))
        if not isinstance(decision, str):
            self.track(row, *decision)
        elif decision == "tracking_lost":
            self.skip("tracking_lost")
            self.pause_tracking("tracking_lost", control_ns)
        elif decision == "wait":
            self.skip("vr_paused")
            self.send_hold(control_ns)
        else:
            if not wait_for_pair(self, decision):
                self.pause_tracking("invalid" if decision == "invalid" else "tracking_lost", control_ns)

    def track(self, row: obs.Observation, target: TeleopAction, initial: RobotState | None) -> None:
        """复核控制权和来源，只有普通跟踪拒解才允许按原租期重发。"""
        previous = self.targets.last
        self.check_recording()
        # 求解过程中可能收到离合或停止，丢弃尚未提交的候选。
        if self.session.poll_operator() or self._apply_clutch():
            self.skip("operator_input")
            return
        if issue := self.observation_issue(row):
            raise commands.FeedbackUnavailable(f"control_sources: {issue}")
        # 读帧或求解期间可能已经恢复新反馈，不能让本次提交覆盖故障前的参考。
        if self.hand_interrupted(self.pause.confirmed_ns if self.pause else None):
            self.skip("hand_feedback")
            self.pause_tracking("hand_feedback", row.control_timestamp_ns)
            return
        if target.reason != self.hold_reason:
            logger.info("Teleop %s", f"保持/等待：{target.reason}" if target.command is None else "恢复有效目标")
            self.hold_reason = target.reason
        if self.pause is not None and initial is None:
            self.skip("reanchor")
            self.send_hold(row.control_timestamp_ns)
            return

        deadline = self.command_deadline(row.control_timestamp_ns, row.vr)
        submission = submit_vr_target(self, row, target, initial, source="teleop", expires_ns=deadline)
        if isinstance(submission, str):
            if submission != "wait":
                self.pause_tracking(submission, row.control_timestamp_ns)
            return
        self.teleoperator.commit(submission, target)
        if self.finished:
            return
        if self.pause is not None:
            self.event("vr_anchored")
            self.pause = None
            logger.info("VR 跟踪恢复，已按实测位姿重新锚定。启用 XHand 时跟随相对手形变化。")
        elif previous is None:
            self.session.audio.play("begin")

    def send_hold(self, control_ns: int, *, brake: bool = False):
        deadline_ns = self.command_deadline(control_ns)
        if deadline_ns is None:
            return
        # 首次腕姿跳变立即制动。仅手部反馈中断时，不为尚未跟随的臂发布目标。
        if (brake or self.targets.last is not None) and not self.robot.arm_hold_pending:
            hold = self.submit_target(commands.ARM_HOLD, arm_expires_ns=deadline_ns)
            assert hold is not None
            deadline_ns = hold.submit_by_ns
        else:
            deadline_ns = self.targets.limit(deadline_ns)
        # 手部保持沿用原提交期限，反馈中断后才重新确认。
        assert self.pause is not None
        if self.pause.confirmed_ns is not None:
            return
        if not self.runtime.hand.enabled:
            self.pause.reset(time.monotonic_ns())
            return
        confirmed = self.hold_hand(deadline_ns=deadline_ns, check_abort=self.robot.check_motion_allowed)
        if confirmed is not None:
            self.pause.reset(confirmed)

    def command_deadline(self, control_ns: int, vr: dict | None = None) -> int | None:
        """跟踪和保持在提交前都要检查取消、连接和新旧目标的时限。"""
        if not self.motion.streaming_allowed(self.epoch):
            raise commands.OperationCancelled("teleop cancelled before submission")
        now = time.monotonic_ns()
        if self.duration_expired(now) or not self.check_vr_connection():
            return None
        return self.teleoperator.deadline(self.targets, control_ns, vr)

    def pause_tracking(self, reason: Literal["clutch", "tracking_lost", "hand_feedback", "invalid"], control_ns: int):
        self.event(reason)
        if self.pause is None:
            self.mark_gap()
            self.pause = VRRecovery(self.robot, self.teleoperator)
            if reason in ("hand_feedback", "invalid"):
                self.pause.requested_ns = control_ns
        elif reason == "hand_feedback":
            # 保留当前 V 请求，通信恢复不得解除人工暂停。
            self.pause.reset(None)
        if reason not in ("hand_feedback", "invalid"):
            self.vr.reset()
            self.pause.requested_ns = None
            self.pause.window.reset()
            if reason == "clutch":
                logger.info("离合暂停。移手后保持腕姿和手形稳定，按 V 对齐恢复，按 S 结束本轮。")
            else:
                logger.warning("VR 跟踪中断，确认恢复后按 V 重新跟随，按 S 结束本轮。")
        self.send_hold(control_ns, brake=reason != "hand_feedback")

    def resume_tracking(self):
        if self.pause is not None and self.pause.requested_ns is None and not self.finished:
            self.event("vr_operator_v")
            self.pause.requested_ns = time.monotonic_ns()
            logger.info("请保持腕姿和手形稳定，等待新的 VR 样本与臂手反馈。")

    def observation_issue(self, row: obs.Observation) -> str | None:
        runtime = self.runtime
        now = time.monotonic_ns()
        issue = row.feedback_issue(runtime.arm, runtime.hand, now_ns=now)
        if issue is None and "camera" in self.streams:
            issue = obs.camera_issue(row.camera, runtime.camera, now_ns=now)
        return issue or self.vr.packet_issue(row, now)

    def check_vr_connection(self) -> bool:
        if self.vr.connected:
            return True
        self.stop("vr_disconnected")
        return False

    def preparation_interrupted(self) -> bool:
        self.robot.check_health()
        self.session.poll_operator()
        if self.motion.hand_safety.fault:
            self.stop(self.robot.stop_reason or "hand_unavailable")
        if not self.finished and not self.motion.operation_current(self.epoch):
            self.stop("preparation_cancelled")
        return self.finished or not self.check_vr_connection()

    def initial_observation(self, after_ns):
        if self.preparation_interrupted():
            return None
        row = obs.read_vr_observation(self.channels, self.robot)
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
            # 到拍后由 run_control_tick 采样，拍间只为停稳检查读取关节。
            if (
                self.pause is not None
                and self.pause.confirmed_ns is not None
                and next_control_ns is not None
                and time.monotonic_ns() < next_control_ns
            ):
                state = self.robot.read_state()
                self.robot.service_feedback(state)
                state.require_feedback(self.runtime.arm, self.runtime.hand)
                if not self.robot.arm_hold_pending:
                    self.pause.observe(state)
            else:
                self.robot.service_feedback()
        except commands.FeedbackUnavailable as exc:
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
            self.stop(self.robot.stop_reason or "executor_stopped_unknown")
        elif motion.quit_requested:
            self.stop("interrupted", reason="quit")
        else:
            self.check_vr_connection()

    def stop(self, detail: str, *, reason: EndReason = "cancelled"):
        """立即停止。已有的结束原因仅在后续发生错误时升级为失败。"""
        self.motion.stop_signal.set()
        if self.finished and (reason != "failed" or self.reason == "failed"):
            return
        if not self.finished:
            self.termination_details = detail
        self.reason = reason
        logger.info("请求结束本段：%s（%s）。", reason, detail)
