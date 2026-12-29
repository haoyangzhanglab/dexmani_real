from __future__ import annotations

import time
from math import cos
from typing import TYPE_CHECKING, Literal, NamedTuple
import numpy as np
from scipy.spatial.transform import Rotation
from dexmani_real.kinematics import IKTargetRejected, robot_model
from dexmani_real.observations import snapshot as obs
from dexmani_real.robots.commands import CommandSubmission, RobotCommand, RobotState
from dexmani_real.robots.errors import CommandExpired
from dexmani_real.robots.standstill import ArmStandstillTracker, HandStandstillTracker
from dexmani_real.teleop.retargeting.landmarks import HandShape
from dexmani_real.teleop.retargeting.wrist import StartPoseRejected, WristMapping, WristTrackingLost, map_wrist, wrist_delta
from dexmani_real.utils import CONTINUITY_FACTOR, logger, reject_if

if TYPE_CHECKING:
    from dexmani_real.kinematics.differential_ik import IKStep
    from dexmani_real.teleop.retargeting.xhand import HandEstimate

class VRRecovery:
    """进入保持后重新累计停稳时间，避免沿用切换前的观测。"""

    def __init__(self, robot, teleoperator):
        self.robot, self.after_ns = robot, time.monotonic_ns()
        self.arm = ArmStandstillTracker(robot.arm_config)
        self.config = teleoperator.config.anchor
        self.hand = HandStandstillTracker(robot.hand_config, self.after_ns) if robot.hand_config.enabled else None
        self.reset()

    def reset(self) -> Literal[False]:
        self.first: dict | None = None
        self.first_shape: HandShape | None = None
        self.samples = 0
        return False

    def _moved(self, vr, shape):
        config, first_shape = self.config, self.first_shape
        distance_m, angle_deg = wrist_delta(self.first, vr)
        if distance_m > config.wrist_stability_m or angle_deg > config.wrist_stability_deg:
            return True
        if shape is None or first_shape is None:
            return False

        tip_shift_m = np.linalg.norm(shape.vectors - first_shape.vectors, axis=1)
        posture_delta_rad = np.abs(shape.posture - first_shape.posture)
        tip_cosines = (shape.directions * first_shape.directions).sum(axis=1)
        limit_rad = np.deg2rad(config.hand_stability_deg)
        return (
            tip_shift_m.max() > config.tip_stability_m
            or posture_delta_rad.max() > limit_rad
            or tip_cosines.min() < cos(limit_rad)
        )

    def ready(self, row, motion: str, shape: HandShape | None) -> bool:
        if motion not in ("fresh", "pending"):
            return self.reset()
        settled_state = self.observe(row)
        vr = row.vr
        config = self.config
        if not row.sampled_since(self.after_ns) or not self.arm.stable_since(vr["wrist_recv_ts_ns"]):
            return self.reset()

        # 未配对时单路移手也会中断稳定窗口，但不能把单路静止算作新样本。
        if self.first is not None and self._moved(vr, shape):
            self.reset()
        if motion != "fresh":
            return False

        if self.first is None:
            self.first, self.first_shape = vr, shape
        self.samples += 1

        required_samples = config.arm_samples if shape is None else config.hand_intervals + 1
        if (
            self.samples < required_samples
            or settled_state is None
            or int(row.arm["timestamp_ns"]) <= self.first["wrist_recv_ts_ns"]
        ):
            return False

        clocks = ("wrist_recv_ts_ns", "landmarks_recv_ts_ns") if shape is not None else ("wrist_recv_ts_ns",)
        stable_ns = min(vr[key] - self.first[key] for key in clocks)
        return stable_ns >= round(config.min_duration_s * 1e9)

    def observe(self, row: RobotState | None = None) -> RobotState | None:
        if row is None:
            row = self.robot.require_feedback()
        now_ns = time.monotonic_ns()
        arm_ns = int(row.arm["timestamp_ns"])
        if arm_ns < self.after_ns:
            return None

        arm_settled = self.arm.observe(row.arm, observed_ns=now_ns)
        if self.first is not None and not self.arm.stable_since(self.first["wrist_recv_ts_ns"]):
            self.reset()
            return None
        if self.hand is None:
            return row if arm_settled else None

        assert row.hand is not None
        hand_settled = self.hand.observe(row.hand, observed_ns=now_ns)
        return row if arm_settled and hand_settled else None

    def recheck(self) -> RobotState | None:
        state = self.observe()
        if state is None:
            self.reset()
        elif self.hand:
            # 求解期间实测可能变化，接管前仍须确认可以原位保持抓握。
            assert state.hand is not None
            robot_model.hand_target_from_feedback(
                state.hand["qpos"],
                self.robot.hand_lower,
                self.robot.hand_upper,
                max_step_rad=robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD,
            )
        return state

class TeleopAction(NamedTuple):
    command: RobotCommand
    wrist: WristMapping
    ik_step: IKStep
    hand_estimate: HandEstimate | None
    anchor_mode: Literal["absolute", "relative"] | None

class VRTeleoperator:
    """以最后一次完整提交为参考。建锚和跟随共用同一对臂手时钟。"""

    def __init__(self, runtime, vr_to_robot_rot: np.ndarray, solver, *, period_ns: int):
        self.config = runtime.teleop
        self.solver = solver

        hand_budget_ns = runtime.hand.submission_budget_ns if runtime.hand.enabled else 0
        self.period_s = period_ns * 1e-9
        # 当前样本还要覆盖下一拍的控制周期和手部提交时间。
        self.renewal_ns = period_ns + hand_budget_ns
        self.vr_lifetime_ns = int(min(self.config.target_max_age_s, self.config.vr_stale_threshold_s) * 1e9)
        self.max_source_age_ns = self.vr_lifetime_ns - self.renewal_ns
        reject_if(self.max_source_age_ns <= 0, "short target lifetime")

        self.rotation = Rotation.from_matrix(vr_to_robot_rot)
        self.hand_retargeter = None
        if runtime.hand.enabled:
            # 只跟踪手腕时无需加载 DexPilot 和 NLopt。
            from dexmani_real.teleop.retargeting.xhand import XHandRetargeter

            self.hand_retargeter = XHandRetargeter(runtime.hand_retargeting, runtime.hand)

        self.max_interval_ns = CONTINUITY_FACTOR * period_ns
        self.clear()

    def clear(self):
        self._last_wrist: tuple[int, dict | None] = (0, None)
        self.last_pair = None
        self.wrist = self.ik_reference = self.hand_reference = None

    def packet_issue(self, row):
        return obs.source_issue("vr", row.vr, self.config.vr_stale_threshold_s, clock="recv_ts_ns")

    def follow(self, row, recovery: VRRecovery | None):
        motion, shape = self._update_pair(row, after_ns=recovery.after_ns if recovery else 0)
        if motion in ("wrist_jump", "expired") or (recovery is None and motion != "fresh"):
            return motion
        if recovery and not recovery.ready(row, motion, shape):
            return "wait"

        try:
            target = self.get_action(row, shape, reanchor=recovery is not None)
        except (WristTrackingLost, robot_model.HandTargetRejected, IKTargetRejected) as exc:
            logger.warning("%s", exc)
            if isinstance(exc, WristTrackingLost):
                return "wrist_jump"
            return "ik_rejected" if isinstance(exc, IKTargetRejected) else "hand_rejected"
        return target, recovery.recheck() if recovery else None

    def _update_pair(self, row, *, after_ns):
        vr, previous = row.vr, self.last_pair
        if vr["recv_ts_ns"] <= after_ns:
            return "before_anchor", None
        if previous and row.control_timestamp_ns - previous["recv_ts_ns"] >= self.vr_lifetime_ns:
            return "expired", None

        # 未配对的腕包也要测速，不能等手形到达后才发现跳变。
        if not self._track_wrist(row):
            return "wrist_jump", None
        age_ns = row.control_timestamp_ns - vr["recv_ts_ns"]
        if age_ns >= self.max_source_age_ns:
            return "source_too_old", None

        shape = None
        if self.hand_retargeter:
            skew_ns = abs(vr["wrist_recv_ts_ns"] - vr["landmarks_recv_ts_ns"])
            if skew_ns > self.config.vr_max_pair_skew_s * 1e9:
                return "pair_skew", None
            if previous is None or vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]:
                try:
                    shape = HandShape(vr["landmarks"], self.hand_retargeter.config.landmarks)
                except robot_model.HandTargetRejected:
                    return "invalid_landmarks", None

        # 同一接收时刻可有多个包。只有各路时间都推进才能生成新目标。
        if previous and (
            vr["wrist_recv_ts_ns"] <= previous["wrist_recv_ts_ns"]
            or (self.hand_retargeter and vr["landmarks_recv_ts_ns"] <= previous["landmarks_recv_ts_ns"])
        ):
            return ("pending" if age_ns <= self.max_interval_ns else "pair_stalled"), shape

        self.last_pair = vr
        return ("fresh", shape) if previous else ("start", None)

    def _track_wrist(self, row) -> bool:
        prev_ns, prev = self._last_wrist
        vr, cfg = row.vr, self.config

        # 重复腕包不能缩短下一次测速间隔。
        if prev and vr["wrist_sequence_id"] <= prev["wrist_sequence_id"]:
            return True
        self._last_wrist = (row.control_timestamp_ns, vr)
        if prev is None:
            return True

        # TCP 可成批到包，控制间隔和接收间隔共用同一单步上限。
        elapsed_ns = max(
            row.control_timestamp_ns - prev_ns,
            vr["wrist_recv_ts_ns"] - prev["wrist_recv_ts_ns"],
        )
        dt_s = min(elapsed_ns, self.max_interval_ns) * 1e-9
        distance_m, angle_deg = wrist_delta(prev, vr)
        return (
            distance_m <= cfg.vr_max_wrist_speed_m_s * dt_s
            and angle_deg <= cfg.vr_max_wrist_angular_speed_deg_s * dt_s
        )

    def deadline(self, targets, row):
        expiry_ns = min(
            row.control_timestamp_ns + int(self.config.target_max_age_s * 1e9),
            row.vr["recv_ts_ns"] + self.vr_lifetime_ns,
        )
        now_ns = time.monotonic_ns()
        reject_if(now_ns >= targets.limit(expiry_ns), "target_expired", CommandExpired)
        return None if now_ns + self.renewal_ns >= expiry_ns else expiry_ns

    def can_wait(self, targets):
        return not targets.expired(time.monotonic_ns() + self.renewal_ns)

    def get_action(self, row, shape: HandShape | None, *, reanchor: bool) -> TeleopAction:
        control_ns = time.monotonic_ns()
        step = self.solver.prepare_step(
            self.ik_reference,
            row.arm["qpos"],
            control_ns=control_ns,
            period_s=self.period_s,
        )

        # 建锚允许从名义工作区边缘起步，跟随时使用内缩范围。
        starting = self.wrist is None
        workspace = self.solver.limits.workspace if starting else self.solver.limits.inner_workspace
        wrist = map_wrist(self.wrist, row.vr, step.eef_pose, self.rotation, workspace, self.config)

        hand_qpos = estimate = None
        anchor_mode: Literal["relative", "absolute"] | None = None
        if retarget := self.hand_retargeter:
            assert shape is not None
            landmarks_ns = row.vr["landmarks_recv_ts_ns"]
            if starting:
                anchor_mode = "relative" if reanchor else "absolute"
                anchor = shape.vectors if reanchor else None
                try:
                    hand_qpos, estimate = retarget.propose_start(
                        row.hand["qpos"], landmarks_ns, self.period_s,
                        anchor=anchor,
                    )
                except ValueError as exc:
                    raise StartPoseRejected(str(exc)) from exc
            else:
                hand_qpos, estimate = retarget.propose_target(
                    shape.vectors, self.hand_reference,
                    landmarks_ns, control_ns, self.period_s,
                )

        arm_qpos = step.command if starting else self.solver.solve(wrist.filtered, step)
        return TeleopAction(RobotCommand(arm_qpos, hand_qpos), wrist, step, estimate, anchor_mode)

    def commit(self, submission: CommandSubmission, target: TeleopAction):
        self.ik_reference, self.wrist = target.ik_step.commit(submission), target.wrist
        self.hand_reference = (submission, target.hand_estimate) if target.hand_estimate else None
