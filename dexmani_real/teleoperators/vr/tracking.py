from __future__ import annotations

import time
from dataclasses import dataclass, replace
from math import cos
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.configs.real import AnchorConfig
from dexmani_real.kinematics import IKTargetRejected, robot_model
from dexmani_real.kinematics.robot_model import HandTargetRejected
from dexmani_real.observations import snapshot as obs
from dexmani_real.retargeting.landmarks import HandShape
from dexmani_real.retargeting.wrist import StartPoseRejected, WristMapping, WristTrackingLost, map_wrist, wrist_delta
from dexmani_real.robots.commands import CommandExpired, CommandSubmission, RobotCommand, RobotState
from dexmani_real.robots.xarm7.protocol import ArmStandstillTracker
from dexmani_real.robots.xhand.protocol import HandStandstillTracker
from dexmani_real.utils import CONTINUITY_FACTOR, logger, reject_if

if TYPE_CHECKING:
    from dexmani_real.kinematics.differential_ik import IKStep
    from dexmani_real.retargeting.xhand import HandEstimate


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
                bound = np.deg2rad(config.hand_stability_deg)
                if tips.max() > config.tip_stability_m or angles.max() > bound or cosines.min() < cos(bound):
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
        self.robot, self.after_ns = robot, time.monotonic_ns()
        self.arm = ArmStandstillTracker(robot.arm_config)
        self.hand = HandStandstillTracker(robot.hand_config, self.after_ns) if robot.hand_config.enabled else None
        self.window = VRAnchorWindow(teleoperator.config.anchor)

    def observe(self, row: RobotState | None = None) -> RobotState | None:
        if row is None:
            row = self.robot.read_state()
            row.require_feedback(self.robot.arm_config, self.robot.hand_config)
        after = self.after_ns
        now, stamp = time.monotonic_ns(), int(row.arm["timestamp_ns"][0])
        if stamp < after:
            return None
        settled = self.arm.observe(row.arm[0], observed_ns=now)
        first = self.window.first
        if first is not None and not self.arm.stable_since(first["wrist_recv_ts_ns"]):
            self.window.reset()
            return None
        if self.hand is None:
            # 纯臂模式沿用三个新腕包的恢复窗口，实测也要推进且整个窗口内停稳。
            return row if self.arm.stable_since(stamp) else None
        assert row.hand is not None
        hand_settled = self.hand.observe(row.hand[0], observed_ns=now)
        return row if settled and hand_settled else None

    def ready(self, row, motion: str, shape: HandShape | None) -> bool:
        """只有新的完整样本才能累计停稳时间。手形零点取最后一帧。"""
        if motion not in ("fresh", "pending"):
            self.window.reset()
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
        return int(row.arm["timestamp_ns"][0]) > start

    def recheck(self) -> RobotState | None:
        state = self.observe()
        if state is None:
            self.window.reset()
        elif self.hand:
            # 建锚时和求解后都执行操作限位检查。越界结束本轮，等待人工检查。
            assert state.hand is not None
            limits = self.robot.hand_lower, self.robot.hand_upper
            tolerance = robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD
            robot_model.hand_target_from_feedback(state.hand["qpos"][0], *limits, max_step_rad=tolerance)
        return state


@dataclass(frozen=True, slots=True)
class TeleopAction:
    command: RobotCommand
    wrist: WristMapping
    ik_step: IKStep
    hand_estimate: HandEstimate | None = None
    anchor_mode: Literal["absolute", "relative"] | None = None

    @property
    def request(self):
        pose = self.wrist.filtered
        return np.concatenate((pose.p, pose.q))


class VRTeleoperator:
    """以最后一次完整提交为参考。建锚和跟随共用同一对臂手时钟。"""

    def __init__(self, runtime, vr_to_robot_rot: np.ndarray, *, control_hz: float | None = None, solver=None):
        # DAgger 接管沿用策略频率，末端策略还可以共用 IK 求解器。
        self.config = runtime.teleop if control_hz is None else replace(runtime.teleop, control_hz=control_hz)
        hand_budget_ns = runtime.hand.submission_budget_ns if runtime.hand.enabled else 0
        self.period_ns = runtime.control_period_ns(self.config.control_hz)
        self.period_s, self.renewal_ns = self.period_ns * 1e-9, self.period_ns + hand_budget_ns
        self.max_source_age_ns = self.config.vr_lifetime_ns - self.renewal_ns
        reject_if(self.max_source_age_ns <= 0, "short target lifetime")
        self.rotation = Rotation.from_matrix(vr_to_robot_rot)
        if solver is None:
            from dexmani_real.kinematics.differential_ik import DifferentialIK

            solver = DifferentialIK(runtime)
        self.solver, self.hand_retargeter = solver, None
        if runtime.hand.enabled:
            from dexmani_real.retargeting.xhand import XHandRetargeter

            self.hand_retargeter = XHandRetargeter(runtime.hand_retargeting, runtime.hand)
        self.max_interval_ns = CONTINUITY_FACTOR * self.period_ns
        sources = ("wrist", "landmarks") if self.hand_retargeter else ("wrist",)
        self._source_fields = [(f"{src}_sequence_id", f"{src}_recv_ts_ns") for src in sources]
        self.clear()

    def clear(self):
        self._wrist, self._wrist_control_ns, self._pair = None, 0, None
        self.wrist: WristMapping | None = None
        self.ik_reference = self.hand_reference = None

    def packet_issue(self, row):
        return obs.source_issue("vr", row.vr, self.config.vr_stale_threshold_s, time.monotonic_ns(), clock="recv_ts_ns")

    def missing_packet(self):
        return "tracking_lost" if self._pair else "wait"

    def follow(self, row, recovery: VRRecovery | None):
        motion, shape = self._update_pair(row, after_ns=recovery.after_ns if recovery else 0)
        if motion == "tracking_lost" or (recovery is None and motion != "fresh"):
            return motion
        if recovery and not recovery.ready(row, motion, shape):
            return "wait"
        try:
            target = self.get_action(row, shape, reanchor=recovery is not None)
        except (WristTrackingLost, HandTargetRejected, IKTargetRejected) as exc:
            logger.warning("%s", exc)
            return "tracking_lost"
        initial = recovery.recheck() if recovery else None
        return target, initial

    def _update_pair(self, row, *, after_ns):
        """只有各路序号和来源时间都推进，才能用这组样本生成新目标。"""
        vr, previous = row.vr, self._pair
        if vr["recv_ts_ns"] <= after_ns:
            return "gap", None
        if previous and row.control_timestamp_ns - previous["recv_ts_ns"] >= self.config.vr_lifetime_ns:
            return "tracking_lost", None
        # 未配对的腕包也检查速度，不能等手形到达后才发现跳变。
        if not self._track_wrist(row):
            return "tracking_lost", None
        age = row.control_timestamp_ns - vr["recv_ts_ns"]
        if age >= self.max_source_age_ns:
            return "gap", None
        shape = None
        if self.hand_retargeter:
            skew = vr["wrist_recv_ts_ns"] - vr["landmarks_recv_ts_ns"]
            if abs(skew) > self.config.vr_max_pair_skew_s * 1e9:
                return "gap", None
            if previous is None or vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]:
                try:
                    shape = HandShape(vr["landmarks"], self.hand_retargeter.config.landmarks)
                except HandTargetRejected:
                    return "invalid", None
        if previous is None:
            self._pair = vr
            return "gap", None
        if any(vr[seq] <= previous[seq] or vr[stamp] <= previous[stamp] for seq, stamp in self._source_fields):
            return ("pending" if age <= self.max_interval_ns else "gap"), shape
        self._pair = vr
        return "fresh", shape

    def _track_wrist(self, row) -> bool:
        """按独立的腕包序号更新运动参考。重复的腕包不能缩短下一次测速间隔。"""
        vr, previous = row.vr, self._wrist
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
        cfg = self.config
        translation_ok = displacement_m <= cfg.vr_max_wrist_speed_m_s * budget_s
        return translation_ok and rotation_deg <= cfg.vr_max_wrist_angular_speed_deg_s * budget_s

    def deadline(self, targets, control_ns, vr):
        expiry = min(
            control_ns + int(self.config.target_max_age_s * 1e9), vr["recv_ts_ns"] + self.config.vr_lifetime_ns
        )
        now = time.monotonic_ns()
        reject_if(now >= targets.limit(expiry), "target_expired", CommandExpired)
        return None if now + self.renewal_ns >= expiry else expiry

    def can_wait(self, targets):
        return not targets.expired(time.monotonic_ns() + self.renewal_ns)

    def get_action(self, row, shape: HandShape | None, *, reanchor: bool) -> TeleopAction:
        control_ns = time.monotonic_ns()
        step = self.solver.prepare_step(
            self.ik_reference, row.arm["qpos"][0], control_ns=control_ns, period_s=self.period_s
        )
        # 实测起点按名义工作区准入。跟随时与点动共用内缩的指令范围。
        starting = self.wrist is None
        workspace = self.solver.limits.workspace if starting else self.solver.limits.inner_workspace
        wrist = map_wrist(self.wrist, row.vr, step.eef_pose, self.rotation, workspace, self.config)
        hand = estimate = None
        mapping: Literal["relative", "absolute"] | None = None
        if self.hand_retargeter:
            assert shape is not None
            retarget = self.hand_retargeter
            stamp, dt = row.vr["landmarks_recv_ts_ns"], self.period_s
            if starting:
                mapping = "relative" if reanchor else "absolute"
                anchor = shape.vectors if reanchor else None
                try:
                    hand, estimate = retarget.propose_start(row.hand["qpos"][0], stamp, dt, anchor=anchor)
                except ValueError as exc:
                    raise StartPoseRejected(str(exc)) from exc
            else:
                hand, estimate = retarget.propose_target(shape.vectors, self.hand_reference, stamp, control_ns, dt)
        arm = step.command if starting else self.solver.solve(wrist.filtered, step)
        return TeleopAction(RobotCommand(arm, hand), wrist, step, estimate, mapping)

    def commit(self, submission: CommandSubmission, target: TeleopAction):
        arm = target.ik_step.commit(submission)
        hand = target.hand_estimate.commit(submission) if target.hand_estimate else None
        self.ik_reference, self.hand_reference, self.wrist = arm, hand, target.wrist
