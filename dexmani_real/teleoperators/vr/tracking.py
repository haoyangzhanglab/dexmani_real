"""示教和人工接管共用的 VR 连续性、锚定和候选目标。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from math import cos
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.configs.real import AnchorConfig
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.robot_model import HandTargetRejected
from dexmani_real.observations import snapshot as obs
from dexmani_real.retargeting.landmarks import HandShape
from dexmani_real.retargeting.wrist import StartPoseRejected, WristMapping, WristTrackingLost, map_wrist, wrist_delta
from dexmani_real.robots.commands import CommandExpired, CommandSubmission, RobotCommand, RobotState
from dexmani_real.robots.xarm7.protocol import ArmStandstillTracker
from dexmani_real.robots.xhand.protocol import HAND_STANDSTILL_DWELL_NS, HandStandstillTracker
from dexmani_real.utils.timing import control_period_ns, max_continuous_interval_ns, sample_is_fresh

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig
    from dexmani_real.kinematics.differential_ik import DifferentialIK, IKReference, IKStep
    from dexmani_real.retargeting.xhand import HandEstimate, HandReference


logger = logging.getLogger(__name__)


class VRAnchorWindow:
    """按完整帧计数。所有可用分量都与窗口首帧比较，避免把慢速移手算作稳定。"""

    def __init__(self, config: AnchorConfig):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.first: dict | None = None
        self.first_shape: HandShape | None = None
        self.samples = 0

    def update(self, vr: dict, shape: HandShape | None, *, fresh: bool) -> bool:
        config = self.config
        if self.first is not None:
            distance, angle = wrist_delta(self.first, vr)
            if distance > config.wrist_stability_m or angle > config.wrist_stability_deg:
                self.reset()
            elif shape is not None and self.first_shape is not None:
                tips = np.linalg.norm(shape.vectors - self.first_shape.vectors, axis=1)
                angles = np.abs(shape.posture - self.first_shape.posture)
                cosines = (shape.directions * self.first_shape.directions).sum(axis=1)
                if (
                    tips.max() > config.tip_stability_m
                    or angles.max() > config.hand_stability_rad
                    or cosines.min() < cos(config.hand_stability_rad)
                ):
                    self.reset()
        # 等待配对时仍能看到单路移手，但不能把它算作新的稳定样本。
        if not fresh:
            return False
        if self.first is None:
            self.first, self.first_shape = vr, shape
        self.samples += 1
        required = config.arm_samples if shape is None else config.hand_intervals + 1
        if self.samples < required:
            return False
        duration = vr["wrist_recv_ts_ns"] - self.first["wrist_recv_ts_ns"]
        if shape is not None:
            duration = min(duration, vr["landmarks_recv_ts_ns"] - self.first["landmarks_recv_ts_ns"])
        return duration >= round(config.min_duration_s * 1e9)


class VRRecovery:
    """新保持回执开始一次停稳检查。反馈按设备时间累计，VR 只在控制拍采样。"""

    def __init__(self, robot, teleoperator):
        self.robot = robot
        self.teleoperator = teleoperator
        self.arm = ArmStandstillTracker(robot.arm_config)
        self.hand = HandStandstillTracker(robot.hand_config) if teleoperator.hand_retargeter is not None else None
        self.window = VRAnchorWindow(teleoperator.config.anchor)
        self.requested_ns: int | None = None
        self.reset(None)

    @property
    def after_ns(self) -> int | None:
        if self.requested_ns is None or self.confirmed_ns is None:
            return None
        return max(self.requested_ns, self.confirmed_ns)

    def reset(self, confirmed_ns: int | None) -> None:
        """新保持清空映射和停稳历史，保留操作员的恢复请求。"""
        self.teleoperator.clear()
        self.confirmed_ns = confirmed_ns
        self.hand_outside_ns: int | None = None
        self.hand_sample_ns = 0
        self.hand_issue: ValueError | None = None
        self.arm.reset()
        if self.hand is not None:
            self.hand.reset()
        self.window.reset()

    def observe(self, row: RobotState | None = None) -> RobotState | None:
        if row is None:
            row = self.robot.read_state()
            row.require_feedback(self.robot.arm_config, self.robot.hand_config)
        after = self.confirmed_ns
        if after is None or (self.robot.hand is not None and self.robot.hand.feedback_after_ns > after):
            self.hand_outside_ns = None
            return None
        now = time.monotonic_ns()
        if self.hand is not None:
            assert row.hand is not None
            self._observe_hand(row.hand[0], after, now)
        stamp = int(row.arm["timestamp_ns"][0])
        if stamp < after:
            return None
        settled = self.arm.observe(row.arm, observed_ns=now)
        first = self.window.first
        if first is not None and not self.arm.stable_since(first["wrist_recv_ts_ns"]):
            self.window.reset()
            return None
        if self.hand is None:
            # 纯臂模式沿用三个新腕包的恢复窗口，实测也要推进且整个窗口内停稳。
            return row if self.arm.stable_since(stamp) else None
        assert row.hand is not None
        hand_settled = self.hand.observe(
            row.hand[0], after_ns=max(after, self.robot.hand.strict_after_ns), observed_ns=now
        )
        return row if settled and hand_settled else None

    def ready(self, row, motion: VRUpdate, shape: HandShape | None) -> bool:
        """只有新的完整样本才能累计停稳时间。手形零点取最后一帧。"""
        if motion not in ("fresh", "pending") or self.robot.arm_hold_pending:
            self.window.reset()
            # 缺包或制动期间只更新手部越界证据，不提前累计建锚所需的停稳窗口。
            if self.hand is not None and self.confirmed_ns is not None:
                self._observe_hand(row.hand[0], self.confirmed_ns, time.monotonic_ns())
            return False
        settled = self.observe(row) is not None
        vr = row.vr
        if not row.sampled_since(self.after_ns, hand_enabled=self.hand is not None) or not self.arm.stable_since(
            vr["wrist_recv_ts_ns"]
        ):
            self.window.reset()
            return False
        if not self.window.update(vr, shape, fresh=motion == "fresh") or not settled:
            return False
        assert self.window.first is not None
        start = self.window.first["wrist_recv_ts_ns"]
        if int(row.arm["timestamp_ns"][0]) <= start:
            return False
        return self._hand_start_ready(row)

    def recheck(self) -> RobotState | None:
        """停稳容差内的漂移仍可能跨过操作限位。"""
        state = self.observe()
        if state is None or not self._hand_start_ready(state):
            self.teleoperator.clear()
            self.window.reset()
            return None
        return state

    def _observe_hand(self, sample, after_ns: int, now: int) -> None:
        after_ns = max(after_ns, self.robot.hand.strict_after_ns)
        stamp = int(sample["timestamp_ns"])
        age = self.robot.hand_config.feedback_max_age_s
        if stamp <= after_ns or not sample_is_fresh(stamp, age, now):
            self.hand_sample_ns = 0
            self.hand_outside_ns = None
            return
        if stamp == self.hand_sample_ns:
            return
        if self.hand_sample_ns <= after_ns or not sample_is_fresh(self.hand_sample_ns, age, stamp):
            self.hand_outside_ns = None
        self.hand_sample_ns = stamp
        try:
            robot_model.hand_target_from_feedback(
                sample["qpos"],
                self.robot.hand_lower,
                self.robot.hand_upper,
                max_step_rad=robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD,
            )
        except ValueError as exc:
            self.hand_issue = exc.with_traceback(None)
            if self.hand_outside_ns is None:
                self.hand_outside_ns = stamp
        else:
            self.hand_issue = self.hand_outside_ns = None

    def _hand_start_ready(self, row: RobotState) -> bool:
        if self.hand is None:
            return True
        assert row.hand is not None
        if self.hand_sample_ns != int(row.hand["timestamp_ns"][0]):
            return False
        if self.hand_issue is None:
            return True
        if not isinstance(self.hand_issue, robot_model.HandTargetRejected):
            raise StartPoseRejected(str(self.hand_issue)) from self.hand_issue
        if self.hand_outside_ns is not None and self.hand_sample_ns - self.hand_outside_ns >= HAND_STANDSTILL_DWELL_NS:
            raise StartPoseRejected(f"手部锚定起点持续越界，{self.hand_issue}")
        return False


TrackingIssue = Literal["pending", "gap", "invalid", "tracking_lost"]
VRUpdate = Literal["fresh"] | TrackingIssue
VRWait = Literal["wait"] | TrackingIssue


class VRFollower:
    def __init__(self, teleoperator, channels):
        self.teleoperator = teleoperator
        self._connection_epoch = channels.vr_connection_epoch
        self._bound_epoch = self._connection_epoch.value
        self.config = teleoperator.config
        self.max_interval_ns = max_continuous_interval_ns(teleoperator.period_ns)
        self.max_source_age_ns = self.config.vr_lifetime_ns - teleoperator.renewal_ns
        self.hand_enabled = teleoperator.hand_retargeter is not None
        sources = ("wrist", "landmarks") if self.hand_enabled else ("wrist",)
        self._source_fields = [(f"{src}_sequence_id", f"{src}_recv_ts_ns") for src in sources]
        self.reset()

    def reset(self):
        self._wrist: dict | None = None
        self._wrist_control_ns = 0
        self._pair: dict | None = None

    @property
    def started(self) -> bool:
        return self._pair is not None

    @property
    def connected(self) -> bool:
        return self._connection_epoch.value == self._bound_epoch

    def begin(self) -> None:
        """只有显式按 V 才能选择当前连接。自动重新锚定沿用原连接。"""
        self._bound_epoch = self._connection_epoch.value
        self.reset()
        logger.info("等待臂手停稳和 VR 锚定。请保持右手可见、腕姿和手形稳定，提示接管成功后再动作。")

    def packet_issue(self, row: obs.Observation, now_ns: int) -> str | None:
        """重连后共享历史中可能仍是旧包，不能用它建立新锚点。"""
        if row.vr is not None and row.vr["connection_epoch"] != self._bound_epoch:
            return "vr_waiting_for_current_connection"
        return obs.source_issue("vr", row.vr, self.config.vr_stale_threshold_s, now_ns, clock="recv_ts_ns")

    def source_issue(self, row: obs.Observation) -> Literal["wait", "tracking_lost"] | None:
        if not self.connected:
            return "tracking_lost"
        if self.packet_issue(row, time.monotonic_ns()):
            return "tracking_lost" if self.started else "wait"
        return None

    def follow(self, row, recovery: VRRecovery | None) -> tuple[TeleopAction, RobotState | None] | VRWait:
        """等待保持期间继续检查已开始的腕姿跟踪。由调用方决定拒解后的处置。"""
        after = recovery.after_ns if recovery else None
        if recovery and after is None and not self.started:
            return "wait"
        # 保持确认之前的腕包只检查失跟，不参加建锚。
        since = recovery.requested_ns if recovery and after is None else after
        motion, shape = self._update_pair(row, after_ns=since)
        if motion == "tracking_lost":
            return motion
        if recovery is None and motion != "fresh":
            return motion
        if recovery and (after is None or not recovery.ready(row, motion, shape)):
            return "wait"
        try:
            target = self.teleoperator.get_action(row, shape, reanchor=recovery is not None)
        except WristTrackingLost as exc:
            logger.warning("%s", exc)
            return "tracking_lost"
        initial = recovery.recheck() if recovery and target.command is not None else None
        return target, initial

    def _update_pair(self, row, *, after_ns: int | None) -> tuple[VRUpdate, HandShape | None]:
        """只有各路序号和来源时间都推进，才能用这组样本生成新目标。"""
        vr = row.vr
        previous = self._pair
        # 保持后允许丢失手形参考，仍须逐拍检查同一连接的腕姿连续性。
        last_seen = previous["recv_ts_ns"] if previous is not None else None
        if after_ns is not None and self._wrist is not None:
            last_seen = self._wrist["wrist_recv_ts_ns"]
        if last_seen is not None and row.control_timestamp_ns - last_seen >= self.config.vr_lifetime_ns:
            return "tracking_lost", None

        before_anchor = after_ns is not None and vr["recv_ts_ns"] <= after_ns
        if before_anchor and self._wrist is None:
            return "gap", None
        # 过晚或尚未配对的包仍参与腕速检查，不能等手形到达后才发现腕姿跳变。
        if not self._track_wrist(row):
            return "tracking_lost", None
        age = row.control_timestamp_ns - vr["recv_ts_ns"]
        if before_anchor or age >= self.max_source_age_ns:
            return "gap", None

        shape = None
        if self.hand_enabled:
            skew = vr["wrist_recv_ts_ns"] - vr["landmarks_recv_ts_ns"]
            if abs(skew) > self.config.vr_max_pair_skew_s * 1e9:
                return "gap", None
            if previous is None or vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]:
                try:
                    shape = HandShape(vr["landmarks"], self.teleoperator.hand_retargeter.config.landmarks)
                except HandTargetRejected:
                    return "invalid", None

        if previous is None or (after_ns is not None and previous["recv_ts_ns"] <= after_ns):
            self._pair = vr
            return "gap", None
        if any(vr[seq] <= previous[seq] or vr[stamp] <= previous[stamp] for seq, stamp in self._source_fields):
            return ("pending" if age <= self.max_interval_ns else "gap"), shape
        self._pair = vr
        return "fresh", shape

    def _track_wrist(self, row) -> bool:
        """按独立的腕包序号更新运动参考。重复的腕包不能缩短下一次测速间隔。"""
        vr = row.vr
        previous = self._wrist
        if previous is not None and vr["wrist_sequence_id"] <= previous["wrist_sequence_id"]:
            return True
        control_interval_ns = row.control_timestamp_ns - self._wrist_control_ns
        self._wrist, self._wrist_control_ns = vr, row.control_timestamp_ns
        if previous is None:
            return True

        wrist_interval_ns = vr["wrist_recv_ts_ns"] - previous["wrist_recv_ts_ns"]
        # TCP 可成批到包，两次新腕包的控制间隔和接收间隔共用同一单步上限。
        budget_s = min(max(control_interval_ns, wrist_interval_ns), self.max_interval_ns) / 1e9
        displacement_m, rotation_deg = wrist_delta(previous, vr)
        if (
            displacement_m <= self.config.vr_max_wrist_speed_m_s * budget_s
            and rotation_deg <= self.config.vr_max_wrist_angular_speed_deg_s * budget_s
        ):
            return True
        logger.warning("VR 腕姿突变，暂停跟随。位移 %.1f mm，转角 %.1f°", displacement_m * 1e3, rotation_deg)
        return False


@dataclass(frozen=True, slots=True)
class TeleopAction:
    command: RobotCommand | None
    reason: str | None
    wrist: WristMapping
    ik_step: IKStep
    hand_estimate: HandEstimate | None = None
    anchor_mode: Literal["absolute", "relative"] | None = None

    @property
    def request(self):
        pose = self.wrist.filtered
        return np.concatenate((pose.p, pose.q))


class VRTeleoperator:
    """以最后一次完整提交为参考。建锚、重发和跟随共用同一对臂手时钟。"""

    def __init__(
        self,
        runtime: RealConfig,
        vr_to_robot_rot: np.ndarray,
        *,
        control_hz: float | None = None,
        solver: DifferentialIK | None = None,
    ):
        # DAgger 接管沿用策略频率，末端策略还可以共用 IK 求解器。
        self.config = runtime.teleop if control_hz is None else replace(runtime.teleop, control_hz=control_hz)
        hand_budget_ns = runtime.hand.submission_budget_ns if runtime.hand.enabled else 0
        self.period_ns = control_period_ns(
            self.config.control_hz,
            hand_budget_ns,
            servo_hz=runtime.arm.servo_hz,
            lifetime_ns=self.config.vr_lifetime_ns,
        )
        self.period_s = self.period_ns * 1e-9
        self.renewal_ns = self.period_ns + hand_budget_ns
        self.rotation = Rotation.from_matrix(vr_to_robot_rot)
        if solver is None:
            from dexmani_real.kinematics.differential_ik import DifferentialIK

            solver = DifferentialIK(runtime)
        self.solver = solver
        self.hand_retargeter = None
        if runtime.hand.enabled:
            from dexmani_real.retargeting.xhand import XHandRetargeter

            self.hand_retargeter = XHandRetargeter(runtime.hand_retargeting, runtime.hand)
        self.clear()

    def deadline(self, targets, control_ns, vr):
        expiry = min(
            control_ns + int(self.config.target_max_age_s * 1e9), vr["recv_ts_ns"] + self.config.vr_lifetime_ns
        )
        now = time.monotonic_ns()
        if now >= targets.limit(expiry):
            raise CommandExpired("target_expired")
        if now + self.renewal_ns >= expiry:
            return None
        return expiry

    def can_wait(self, targets):
        return not targets.expired(time.monotonic_ns() + self.renewal_ns)

    def recording_parameters(self):
        params: dict = {
            "teleop": self.config,
            "vr_to_robot_rotation": self.rotation.as_matrix().tolist(),
            "wrist_filter": {"method": "exponential", "cutoff": "f_min+beta*error", "clock": "wrist_recv_ts_ns"},
        }
        if self.hand_retargeter is not None:
            params["hand_retargeting"] = self.hand_retargeter.config
            params["hand_retargeting_solver"] = self.hand_retargeter.solver_metadata()
        return params

    def clear(self):
        self.wrist: WristMapping | None = None
        self.ik_reference: IKReference | None = None
        self.hand_reference: HandReference | None = None

    def get_action(self, row, shape: HandShape | None, *, reanchor: bool) -> TeleopAction:
        control_ns = time.monotonic_ns()
        step = self.solver.prepare_step(
            self.ik_reference, row.arm["qpos"][0], control_ns=control_ns, period_s=self.period_s
        )
        # 实测起点按名义工作区准入。跟随时与点动共用内缩的指令范围。
        starting = self.wrist is None
        workspace = self.solver.limits.workspace if starting else self.solver.limits.inner_workspace
        wrist = map_wrist(self.wrist, row.vr, step.eef_pose, self.rotation, workspace, self.config)
        if starting:
            return self._anchor_action(row, shape, wrist, step, reanchor)

        hand = estimate = None
        if self.hand_retargeter is not None:
            assert shape is not None
            try:
                hand, estimate = self.hand_retargeter.propose_target(
                    shape.vectors,
                    reference=self.hand_reference,
                    source_ns=row.vr["landmarks_recv_ts_ns"],
                    timestamp_ns=control_ns,
                    period_s=self.period_s,
                )
            except HandTargetRejected as exc:
                return TeleopAction(None, str(exc), wrist, step)
        result = self.solver.solve(wrist.filtered, step)
        if result.reason == "ik_tracking_limit":
            raise WristTrackingLost("ik_tracking_limit，实测关节滞后，暂停跟随")
        if result.qpos is None:
            return TeleopAction(None, result.reason, wrist, step)
        return TeleopAction(RobotCommand(result.qpos, hand), None, wrist, step, estimate)

    def _anchor_action(self, row, shape, wrist, step, relative):
        """首帧保持实测臂姿。接管时还要以实测抓握为零点，防止突然松手。"""
        if self.hand_retargeter is None:
            return TeleopAction(RobotCommand(step.command), None, wrist, step)
        assert shape is not None
        try:
            hand, estimate = self.hand_retargeter.propose_start(
                row.hand["qpos"][0],
                source_ns=row.vr["landmarks_recv_ts_ns"],
                period_s=self.period_s,
                anchor=shape.vectors if relative else None,
            )
        except ValueError as exc:
            raise StartPoseRejected(f"手部起点不可用，{exc}") from exc
        return TeleopAction(
            RobotCommand(step.command, hand), None, wrist, step, estimate, "relative" if relative else "absolute"
        )

    def commit(self, submission: CommandSubmission, target: TeleopAction):
        """两路时间均通过校验后才更新参考。重发保留旧腕姿和手形估计。"""
        arm = target.ik_step.commit(submission)
        hand = None
        if self.hand_retargeter is not None:
            qpos = submission.command.hand_qpos
            reply = submission.hand_writes[-1].reply_ns if submission.hand_writes else None
            confirmed = submission.hand_confirmed_ns
            if qpos is None or reply is None or confirmed is None or not arm.submitted_ns <= reply <= confirmed:
                raise ValueError("invalid hand SDK reply or confirmation time")
            hand = self.hand_retargeter.next_reference(
                self.hand_reference, qpos, timestamp_ns=reply, estimate=target.hand_estimate
            )
        self.ik_reference, self.hand_reference = arm, hand
        if target.command is not None:
            self.wrist = target.wrist
