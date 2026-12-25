from __future__ import annotations

import time
from math import cos
from typing import TYPE_CHECKING, Literal, NamedTuple
import numpy as np
from scipy.spatial.transform import Rotation
from dexmani_real.kinematics import IKTargetRejected, robot_model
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

class VRRecovery:
    """保持回执后累计停稳时间。新配对才能计数，单路移手也能打断稳定窗口。"""
    def __init__(self, robot, teleoperator):
        self.robot, self.after_ns = robot, time.monotonic_ns()
        self.arm, self.config = ArmStandstillTracker(robot.arm_config), teleoperator.config.anchor
        self.hand = HandStandstillTracker(robot.hand_config, self.after_ns) if robot.hand_config.enabled else None
        self.reset()

    def reset(self) -> Literal[False]:
        self.first: dict | None = None
        self.first_shape: HandShape | None = None
        self.samples = 0
        return False

    def _moved(self, vr, shape):
        config, first = self.config, self.first_shape
        distance, angle = wrist_delta(self.first, vr)
        if distance > config.wrist_stability_m or angle > config.wrist_stability_deg:
            return True
        if shape is None or first is None:
            return False
        tips = np.linalg.norm(shape.vectors - first.vectors, axis=1)
        angles = np.abs(shape.posture - first.posture)
        cosines = (shape.directions * first.directions).sum(axis=1)
        bound = np.deg2rad(config.hand_stability_deg)
        return tips.max() > config.tip_stability_m or angles.max() > bound or cosines.min() < cos(bound)

    def ready(self, row, motion: str, shape: HandShape | None) -> bool:
        if motion not in ("fresh", "pending"):
            return self.reset()
        settled, vr, config = self.observe(row), row.vr, self.config
        if not row.sampled_since(self.after_ns) or not self.arm.stable_since(vr["wrist_recv_ts_ns"]):
            return self.reset()
        if self.first is not None and self._moved(vr, shape):
            self.reset()
        if motion != "fresh":  # 等待配对时仍能看到单路移手，但不能把它算作新的稳定样本。
            return False
        if self.first is None:
            self.first, self.first_shape = vr, shape
        self.samples += 1
        required = config.arm_samples if shape is None else config.hand_intervals + 1
        if (self.samples < required or settled is None or int(row.arm["timestamp_ns"]) <= self.first["wrist_recv_ts_ns"]):
            return False
        clocks = ("wrist_recv_ts_ns", "landmarks_recv_ts_ns") if shape is not None else ("wrist_recv_ts_ns", )
        return min(vr[key] - self.first[key] for key in clocks) >= round(config.min_duration_s * 1e9)

    def observe(self, row: RobotState | None = None) -> RobotState | None:
        if row is None:
            row = self.robot.require_feedback()
        now, stamp = time.monotonic_ns(), int(row.arm["timestamp_ns"])
        if stamp < self.after_ns:
            return None
        settled = self.arm.observe(row.arm, observed_ns=now)
        if self.first is not None and not self.arm.stable_since(self.first["wrist_recv_ts_ns"]):
            self.reset()
            return None
        if self.hand is None:
            return row if self.arm.stable_since(stamp) else None
        assert row.hand is not None
        hand_settled = self.hand.observe(row.hand, observed_ns=now)
        return row if settled and hand_settled else None

    def recheck(self) -> RobotState | None:
        state = self.observe()
        if state is None:
            self.reset()
        elif self.hand:
            assert state.hand is not None  # 建锚时和求解后都执行操作限位检查。越界结束本轮，等待人工检查。
            robot_model.hand_target_from_feedback(state.hand["qpos"], self.robot.hand_lower, self.robot.hand_upper,
                                                  max_step_rad=robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD)
        return state

class TeleopAction(NamedTuple):
    command: RobotCommand
    wrist: WristMapping
    ik_step: IKStep
    hand_estimate: HandEstimate | None = None
    anchor_mode: Literal["absolute", "relative"] | None = None

class VRTeleoperator:
    """以最后一次完整提交为参考。建锚和跟随共用同一对臂手时钟。"""
    def __init__(self, runtime, vr_to_robot_rot: np.ndarray, solver):
        self.config, self.solver = runtime.teleop, solver
        hand_budget_ns = runtime.hand.submission_budget_ns if runtime.hand.enabled else 0
        self.period_ns = runtime.control_period_ns(self.config.control_hz)
        self.period_s, self.renewal_ns = self.period_ns * 1e-9, self.period_ns + hand_budget_ns
        self.vr_lifetime_ns = int(min(self.config.target_max_age_s, self.config.vr_stale_threshold_s) * 1e9)
        self.max_source_age_ns = self.vr_lifetime_ns - self.renewal_ns
        reject_if(self.max_source_age_ns <= 0, "short target lifetime")
        self.rotation = Rotation.from_matrix(vr_to_robot_rot)
        self.hand_retargeter = None
        if runtime.hand.enabled:
            from dexmani_real.retargeting.xhand import XHandRetargeter
            self.hand_retargeter = XHandRetargeter(runtime.hand_retargeting, runtime.hand)
        self.max_interval_ns = CONTINUITY_FACTOR * self.period_ns
        sources = ("wrist", "landmarks") if self.hand_retargeter else ("wrist", )
        self._source_fields = [(f"{src}_sequence_id", f"{src}_recv_ts_ns") for src in sources]
        self.clear()

    def clear(self):
        self._last_wrist_sample = self.last_pair = None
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

    def _update_pair(self, row, *, after_ns):  # 只有各路序号和来源时间都推进，才能用这组样本生成新目标。
        vr, previous = row.vr, self.last_pair
        if vr["recv_ts_ns"] <= after_ns:
            return "before_anchor", None
        expired = previous and row.control_timestamp_ns - previous["recv_ts_ns"] >= self.vr_lifetime_ns
        if expired:
            return "expired", None
        if not self._track_wrist(row):  # 未配对的腕包也检查速度，不能等手形到达后才发现跳变。
            return "wrist_jump", None
        age = row.control_timestamp_ns - vr["recv_ts_ns"]
        if age >= self.max_source_age_ns:
            return "source_too_old", None
        shape = None
        if self.hand_retargeter:
            if abs(vr["wrist_recv_ts_ns"] - vr["landmarks_recv_ts_ns"]) > self.config.vr_max_pair_skew_s * 1e9:
                return "pair_skew", None
            if previous is None or vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]:
                try:
                    shape = HandShape(vr["landmarks"], self.hand_retargeter.config.landmarks)
                except robot_model.HandTargetRejected:
                    return "invalid_landmarks", None
        if previous and any(vr[seq] <= previous[seq] or vr[t] <= previous[t] for seq, t in self._source_fields):
            return ("pending" if age <= self.max_interval_ns else "pair_stalled"), shape
        self.last_pair = vr
        return ("fresh", shape) if previous else ("start", None)

    def _track_wrist(self, row) -> bool:  # 按独立的腕包序号更新运动参考。重复的腕包不能缩短下一次测速间隔。
        prev, vr, cfg = self._last_wrist_sample, row.vr, self.config
        if prev and vr["wrist_sequence_id"] <= prev.vr["wrist_sequence_id"]:
            return True
        self._last_wrist_sample = row
        if prev is None:
            return True
        # TCP 可成批到包，控制间隔和接收间隔共用同一单步上限。
        elapsed = max(row.control_timestamp_ns - prev.control_timestamp_ns, vr["wrist_recv_ts_ns"] - prev.vr["wrist_recv_ts_ns"])
        dt = min(elapsed, self.max_interval_ns) * 1e-9
        distance, angle = wrist_delta(prev.vr, vr)
        return distance <= cfg.vr_max_wrist_speed_m_s * dt and angle <= cfg.vr_max_wrist_angular_speed_deg_s * dt

    def deadline(self, targets, row):
        expiry = min(row.control_timestamp_ns + int(self.config.target_max_age_s * 1e9), row.vr["recv_ts_ns"] + self.vr_lifetime_ns)
        now = time.monotonic_ns()
        reject_if(now >= targets.limit(expiry), "target_expired", CommandExpired)
        return None if now + self.renewal_ns >= expiry else expiry

    def can_wait(self, targets):
        return not targets.expired(time.monotonic_ns() + self.renewal_ns)

    def get_action(self, row, shape: HandShape | None, *, reanchor: bool) -> TeleopAction:
        control_ns = time.monotonic_ns()
        step = self.solver.prepare_step(self.ik_reference, row.arm["qpos"], control_ns=control_ns, period_s=self.period_s)
        starting = self.wrist is None  # 实测起点按名义工作区准入。跟随时与点动共用内缩的指令范围。
        workspace = self.solver.limits.workspace if starting else self.solver.limits.inner_workspace
        wrist = map_wrist(self.wrist, row.vr, step.eef_pose, self.rotation, workspace, self.config)
        hand = estimate = None
        mapping: Literal["relative", "absolute"] | None = None
        if retarget := self.hand_retargeter:
            assert shape is not None
            stamp, dt = row.vr["landmarks_recv_ts_ns"], self.period_s
            if starting:
                mapping, anchor = "relative" if reanchor else "absolute", shape.vectors if reanchor else None
                try:
                    hand, estimate = retarget.propose_start(row.hand["qpos"], stamp, dt, anchor=anchor)
                except ValueError as exc:
                    raise StartPoseRejected(str(exc)) from exc
            else:
                hand, estimate = retarget.propose_target(shape.vectors, self.hand_reference, stamp, control_ns, dt)
        arm = step.command if starting else self.solver.solve(wrist.filtered, step)
        return TeleopAction(RobotCommand(arm, hand), wrist, step, estimate, mapping)

    def commit(self, submission: CommandSubmission, target: TeleopAction):
        self.ik_reference, self.wrist = target.ik_step.commit(submission), target.wrist
        self.hand_reference = (submission, target.hand_estimate) if target.hand_estimate else None
