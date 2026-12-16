"""遥操作 IK、VR 锚点映射与手部重定向。"""

from dataclasses import asdict, dataclass, replace
from typing import cast

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.configs.real import RealConfig
from dexmani_real.configs.teleop import TeleopConfig
from dexmani_real.control.ik import IKReference, IKSolver
from dexmani_real.devices.commands import CommandSubmission, RobotCommand
from dexmani_real.geometry.pose import WXYZ_TO_XYZW, XYZW_TO_WXYZ, Pose
from dexmani_real.geometry.robot_model import HandTargetRejected, hand_reference_from_feedback
from dexmani_real.teleop.retargeting.filtering import LandmarkFilterState
from dexmani_real.teleop.retargeting.landmarks import HandAnchor, PalmLandmarks


class StartPoseRejected(ValueError):
    """实测起点无法建立 VR 映射。"""


@dataclass(frozen=True)
class TeleopAction:
    command: RobotCommand | None
    reason: str | None
    pose: Pose
    ik_anchor: np.ndarray
    discarded_position_m: np.ndarray
    retarget_qpos: np.ndarray | None
    filter_state: LandmarkFilterState | None = None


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

    def target(self, row) -> tuple[Pose, np.ndarray]:
        """位置先投影再做 EMA，并返回本拍超出工作空间的位移。"""
        previous = self.previous
        desired_position = self.eef_origin + self.config.vr_pos_scale * self.rotation.apply(
            row.vr["wrist_pos"] - self.wrist_origin
        )
        if not np.isfinite(desired_position).all():
            raise ValueError("VR mapped position must be finite")
        position = np.clip(desired_position, *self.workspace.T)
        rotation = self.rotation * Rotation.from_quat(row.vr["wrist_quat_wxyz"][WXYZ_TO_XYZW]) * self.rotation_right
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
        import nlopt

        retargeter = self.hand_retargeter
        assert retargeter is not None and retargeter.calibration is not None
        calibration = retargeter.calibration
        return {
            "teleop": asdict(self.config),
            "vr_to_robot_rotation": self.rotation.as_matrix().tolist(),
            "hand_retargeting": asdict(retargeter.config),
            "hand_retargeting_solver": {
                "name": "DexPilot SLSQP",
                "gradient": "analytic",
                "nlopt_version": nlopt.__version__,
                "pinocchio_version": retargeter.fk.pin.__version__,
            },
            "hand_retargeting_calibration": {
                "bone_lengths": calibration.bone_lengths.tolist(),
                "palm_width": calibration.palm_width,
            },
        }

    def clear(self):
        self.relative_hand_anchor: HandAnchor | None = None
        self.wrist: WristMapping | None = None
        self.ik_reference: IKReference | None = None
        if self.hand_retargeter is not None:
            self.hand_retargeter.clear()

    def _start_mapping(self, row, arm_qpos, hand_target, relative_hand_reference) -> WristMapping:
        """先核对腕部和手部起点，两者都可用后才保存映射。"""
        pose = self.solver.eef_pose(arm_qpos)
        wrist = WristMapping(self.solver.workspace, self.config, self.rotation, pose, row.vr)
        retargeter = self.hand_retargeter
        if retargeter is None:
            return wrist
        measured = row.hand["qpos"][0]
        anchor = None
        if relative_hand_reference is None:
            initial = measured if hand_target is None else hand_target
        else:
            initial = relative_hand_reference
            robot_q = hand_reference_from_feedback(measured, *retargeter.limits.T)
            anchor = HandAnchor(robot_q, initial, PalmLandmarks(row.vr["landmarks"]).points)
        try:
            retargeter.reset(initial, timestamp_ns=row.observation_timestamp_ns)
        except HandTargetRejected as exc:
            raise StartPoseRejected(f"手部实测参考不满足要求，请先就位后再次按 B。{exc}") from exc
        self.relative_hand_anchor = anchor
        return wrist

    def get_action(self, row, *, control_ns: int, hand_target=None, relative_hand_reference=None) -> TeleopAction:
        """首拍沿用 IK 已核对的实测起点。示教可沿用上次手部目标，接管使用相对手形。"""
        step = self.solver.prepare_step(
            self.ik_reference, row.arm["qpos"][0], control_ns=control_ns, period_s=1 / self.config.control_hz
        )
        if self.wrist is None:
            self.wrist = self._start_mapping(row, step.command, hand_target, relative_hand_reference)

        target, discarded_position_m = self.wrist.target(row)
        retargeter = self.hand_retargeter
        hand = retarget_qpos = filter_state = None
        if retargeter is not None:
            anchor = self.relative_hand_anchor
            retarget_qpos, reason, filter_state = retargeter.propose_target(
                row.vr["landmarks"],
                timestamp_ns=control_ns,
                anchor=anchor,
                landmarks_ns=int(row.vr["landmarks_recv_ts_ns"]),
            )
            if retarget_qpos is None:
                return TeleopAction(None, reason, target, step.anchor, discarded_position_m, None)
            hand = retarget_qpos
            if anchor is not None:
                hand = np.clip(anchor.robot_qpos + (hand - anchor.human_qpos), *retargeter.limits.T)

        result = self.solver.solve(target, step)
        return TeleopAction(
            RobotCommand(result.qpos, hand) if result.qpos is not None else None,
            result.reason,
            target,
            step.anchor,
            discarded_position_m,
            retarget_qpos,
            filter_state if result.qpos is not None else None,
        )

    def commit(self, submission: CommandSubmission, target: TeleopAction):
        accepted = target.command is not None
        if self.hand_retargeter is not None:
            # 普通遥操作拒解时可以重新提交上一条完整命令。
            q = target.retarget_qpos if accepted else submission.command.hand_qpos
            self.hand_retargeter.commit(
                cast(np.ndarray, q), timestamp_ns=submission.action_timing[1], filter_state=target.filter_state
            )
        self.ik_reference = IKReference.from_submission(submission, target.ik_anchor)
        if accepted:
            assert self.wrist is not None
            self.wrist.accept(target.pose, target.discarded_position_m)
