"""遥操作 IK、VR 锚点映射与手部重定向。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.configs.real import RealConfig
from dexmani_real.configs.teleop import TeleopConfig
from dexmani_real.control.ik import IKReference, IKSolver
from dexmani_real.devices.commands import CommandSubmission, RobotCommand
from dexmani_real.geometry.pose import WXYZ_TO_XYZW, XYZW_TO_WXYZ, Pose
from dexmani_real.geometry.robot_model import HandTargetRejected

if TYPE_CHECKING:
    from dexmani_real.teleop.retargeting.solver import HandEstimate


class StartPoseRejected(ValueError):
    """实测起点无法建立 VR 映射。"""


@dataclass(frozen=True)
class TeleopAction:
    command: RobotCommand | None
    reason: str | None
    pose: Pose
    ik_anchor: np.ndarray
    discarded_position_m: np.ndarray
    hand_estimate: HandEstimate | None = None


class WristMapping:
    """单个连续段的腕部锚点与已接受的 EMA 目标。"""

    def __init__(self, workspace: np.ndarray, config: TeleopConfig, rotation: Rotation, pose: Pose, vr: dict):
        self.workspace = workspace
        if (pose.p < self.workspace[:, 0] - 1e-9).any() or (pose.p > self.workspace[:, 1] + 1e-9).any():
            raise StartPoseRejected("实测末端超出允许的起点范围；请手动就位或调整范围后重试")
        self.config = config
        self.rotation = rotation
        self.wrist_origin = vr["wrist_pos"]
        self.eef_origin = pose.p
        wrist_rotation = Rotation.from_quat(vr["wrist_quat_wxyz"][WXYZ_TO_XYZW])
        self.rotation_right = (rotation * wrist_rotation).inv() * Rotation.from_quat(pose.q[WXYZ_TO_XYZW])
        self.previous = pose

    def target(self, vr: dict) -> tuple[Pose, np.ndarray]:
        """位置先投影再做 EMA，并返回本拍超出工作空间的位移。"""
        previous = self.previous
        desired_position = self.eef_origin + self.config.vr_pos_scale * self.rotation.apply(
            vr["wrist_pos"] - self.wrist_origin
        )
        if not np.isfinite(desired_position).all():
            raise ValueError("VR mapped position must be finite")
        position = np.clip(desired_position, *self.workspace.T)
        rotation = self.rotation * Rotation.from_quat(vr["wrist_quat_wxyz"][WXYZ_TO_XYZW]) * self.rotation_right
        previous_rotation = Rotation.from_quat(previous.q[WXYZ_TO_XYZW])
        relative = previous_rotation.inv() * rotation
        smoothed = previous_rotation * Rotation.from_rotvec(self.config.ema_alpha_rot * relative.as_rotvec())
        alpha_pos = self.config.ema_alpha_pos
        filtered = alpha_pos * position + (1.0 - alpha_pos) * previous.p
        target = Pose(np.clip(filtered, *self.workspace.T), smoothed.as_quat()[XYZW_TO_WXYZ])
        return target, desired_position - position

    def accept(self, pose: Pose, discarded_position_m: np.ndarray) -> None:
        # 忘掉被裁掉的平移，手势反向时从工作空间边沿立即响应。
        self.eef_origin = self.eef_origin - discarded_position_m
        self.previous = pose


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
        self.period_ns = self.config.validate()
        runtime.vr.validate()
        self.rotation = Rotation.from_matrix(vr_to_robot_rot)
        self.solver = solver if solver is not None else IKSolver(runtime)
        self.hand_retargeter = None
        if runtime.hand.enabled:
            from dexmani_real.teleop.retargeting.solver import HandRetargeter

            self.hand_retargeter = HandRetargeter(runtime.hand_retargeting, runtime.hand)
        self.clear()

    def recording_parameters(self):
        params = {"teleop": asdict(self.config), "vr_to_robot_rotation": self.rotation.as_matrix().tolist()}
        if self.hand_retargeter is not None:
            params["hand_retargeting"] = asdict(self.hand_retargeter.config)
            params["hand_retargeting_solver"] = self.hand_retargeter.recording_parameters()
        return params

    def clear(self):
        self.wrist: WristMapping | None = None
        self.ik_reference: IKReference | None = None
        if self.hand_retargeter is not None:
            self.hand_retargeter.clear()

    def _start_mapping(self, row, arm_qpos, hand_target, relative_hand_vectors) -> WristMapping:
        """普通示教可沿用上次手部目标，接管以当前实测手姿为起点。"""
        pose = self.solver.eef_pose(arm_qpos)
        wrist = WristMapping(self.solver.workspace, self.config, self.rotation, pose, row.vr)
        if self.hand_retargeter is not None:
            initial = row.hand["qpos"][0] if hand_target is None or relative_hand_vectors is not None else hand_target
            anchor = None
            if relative_hand_vectors is not None:
                anchor = int(row.vr["landmarks_sequence_id"]), relative_hand_vectors
            try:
                self.hand_retargeter.reset(initial, timestamp_ns=row.observation_timestamp_ns, anchor=anchor)
            except HandTargetRejected as exc:
                raise StartPoseRejected(f"手部起点不可用，请核对实测手形和操作限位。{exc}") from exc
        return wrist

    def get_action(
        self, row, *, control_ns: int, hand_target=None, relative_hand_vectors: np.ndarray | None = None
    ) -> TeleopAction:
        period_s = 1 / self.config.control_hz
        step = self.solver.prepare_step(self.ik_reference, row.arm["qpos"][0], control_ns=control_ns, period_s=period_s)
        if self.wrist is None:
            self.wrist = self._start_mapping(row, step.command, hand_target, relative_hand_vectors)

        target, discarded = self.wrist.target(row.vr)
        hand = estimate = None
        if self.hand_retargeter is not None:
            try:
                hand, estimate = self.hand_retargeter.propose_target(
                    row.vr["landmarks"],
                    int(row.vr["landmarks_sequence_id"]),
                    timestamp_ns=control_ns,
                    period_s=period_s,
                )
            except HandTargetRejected as exc:
                return TeleopAction(None, str(exc), target, step.anchor, discarded)

        result = self.solver.solve(target, step)
        if result.qpos is None:
            return TeleopAction(None, result.reason, target, step.anchor, discarded)
        return TeleopAction(RobotCommand(result.qpos, hand), None, target, step.anchor, discarded, estimate)

    def commit(self, submission: CommandSubmission, target: TeleopAction):
        if self.hand_retargeter is not None:
            self.hand_retargeter.commit(
                cast(np.ndarray, submission.command.hand_qpos),
                timestamp_ns=submission.action_timing[1],
                estimate=target.hand_estimate,
            )
        self.ik_reference = IKReference.from_submission(submission, target.ik_anchor)
        if target.command is not None:
            assert self.wrist is not None
            self.wrist.accept(target.pose, target.discarded_position_m)
