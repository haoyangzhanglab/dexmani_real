"""遥操作 IK、VR 锚点映射与手部重定向。"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.configs.real import RealConfig
from dexmani_real.control.ik import IKReference, IKSolver, IKStep
from dexmani_real.devices.commands import CommandExpired, CommandSubmission, RobotCommand
from dexmani_real.geometry.robot_model import HandTargetRejected
from dexmani_real.teleop.recovery import anchor_parameters
from dexmani_real.teleop.wrist import StartPoseRejected, WristMapping, WristTrackingLost, map_wrist

if TYPE_CHECKING:
    from dexmani_real.teleop.retargeting.landmarks import HandShape
    from dexmani_real.teleop.retargeting.solver import HandEstimate, HandReference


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
    def __init__(
        self,
        runtime: RealConfig,
        vr_to_robot_rot: np.ndarray,
        *,
        control_hz: float | None = None,
        solver: IKSolver | None = None,
    ):
        # DAgger 接管沿用策略频率，末端策略还可以共用 IK 求解器。
        self.config = runtime.teleop if control_hz is None else replace(runtime.teleop, control_hz=control_hz)
        hand_budget_ns = runtime.hand.submission_budget_ns if runtime.hand.enabled else 0
        self.period_ns = self.config.validate(hand_budget_ns=hand_budget_ns, servo_hz=runtime.arm.servo_hz)
        self.period_s = self.period_ns * 1e-9
        self.renewal_ns = self.period_ns + hand_budget_ns
        runtime.vr.validate()
        self.rotation = Rotation.from_matrix(vr_to_robot_rot)
        self.solver = solver if solver is not None else IKSolver(runtime)
        self.hand_retargeter = None
        if runtime.hand.enabled:
            from dexmani_real.teleop.retargeting.solver import HandRetargeter

            self.hand_retargeter = HandRetargeter(runtime.hand_retargeting, runtime.hand)
        self.clear()

    def deadline(self, targets, control_ns, vr):
        """跟踪还要为下一拍续租留足时间，制动不依赖 VR 更新。"""
        expiry = control_ns + int(self.config.target_max_age_s * 1e9)
        if vr is not None:
            expiry = min(expiry, vr["recv_ts_ns"] + self.config.vr_lifetime_ns)
        now = time.monotonic_ns()
        if now >= targets.limit(expiry):
            raise CommandExpired("target_expired")
        if vr is not None and now + self.renewal_ns >= expiry:
            return None
        return expiry

    def can_wait(self, targets):
        return not targets.expired(time.monotonic_ns() + self.renewal_ns)

    def recording_parameters(self):
        params = {
            "teleop": asdict(self.config),
            "vr_to_robot_rotation": self.rotation.as_matrix().tolist(),
            "wrist_filter": {"position_cutoff": "max(f_min,beta*error)", "rotation_cutoff": "f_min+beta*error"},
        }
        if self.hand_retargeter is not None:
            params["hand_retargeting"] = asdict(self.hand_retargeter.config)
            params["hand_retargeting_solver"] = self.hand_retargeter.recording_parameters()
            params["relative_hand_anchor"] = anchor_parameters()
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
        workspace = self.solver.workspace if starting else self.solver.inner_workspace
        wrist = map_wrist(self.wrist, row.vr, step.eef_pose, self.rotation, workspace, self.config)
        retargeter = self.hand_retargeter
        hand = estimate = None
        if starting:
            # 锚定首帧直接保持实测臂姿，恢复时用当前手形建立相对零点。
            mode: Literal["absolute", "relative"] | None = None
            if retargeter is not None:
                assert shape is not None
                mode = "relative" if reanchor else "absolute"
                try:
                    hand, estimate = retargeter.propose_start(
                        row.hand["qpos"][0],
                        source_ns=row.vr["landmarks_recv_ts_ns"],
                        period_s=self.period_s,
                        anchor=shape if reanchor else None,
                    )
                except ValueError as exc:
                    raise StartPoseRejected(f"手部起点不可用，{exc}") from exc
            return TeleopAction(RobotCommand(step.command, hand), None, wrist, step, estimate, mode)

        if retargeter is not None:
            assert shape is not None
            try:
                hand, estimate = retargeter.propose_target(
                    shape,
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

    def commit(self, submission: CommandSubmission, target: TeleopAction):
        """两路时间均通过校验后才更新参考。重发保留旧腕姿和手形估计。"""
        arm = target.ik_step.commit(submission)
        hand = None
        if self.hand_retargeter is not None:
            hand = self.hand_retargeter.next_reference(
                self.hand_reference,
                cast(np.ndarray, submission.command.hand_qpos),
                timestamp_ns=submission.action_timing[1],
                estimate=target.hand_estimate,
            )
        self.ik_reference, self.hand_reference = arm, hand
        if target.command is not None:
            self.wrist = target.wrist
