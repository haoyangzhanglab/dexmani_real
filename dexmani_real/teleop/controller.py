"""VR 锚点映射、手部重定向与提交后的位姿平滑。"""

import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from typing import cast

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.config.real import RealConfig
from dexmani_real.config.teleop import TeleopConfig
from dexmani_real.control.ik import IKReference, IKSolver
from dexmani_real.geometry.pose import WXYZ_TO_XYZW, XYZW_TO_WXYZ, Pose
from dexmani_real.geometry.robot_model import HandTargetRejected, hand_reference_from_feedback
from dexmani_real.retargeting.filtering import LandmarkFilterState
from dexmani_real.retargeting.landmarks import HandAnchor, PalmLandmarks
from dexmani_real.robot.commands import CommandSubmission, RobotCommand
from dexmani_real.utils.timing import optional_diagnostic


class StartPoseRejected(ValueError):
    """实测起点无法建立 VR 映射。"""


@dataclass(frozen=True)
class VRTarget:
    command: RobotCommand | None
    reason: str | None
    pose: Pose
    ik_anchor: np.ndarray
    discarded_position_m: np.ndarray
    retarget_qpos: np.ndarray | None
    filter_state: LandmarkFilterState | None = None


class WristMapping:
    """单个连续段的腕部锚点与已接受的 EMA 目标。"""

    def __init__(
        self,
        solver: IKSolver,
        config: TeleopConfig,
        rotation: Rotation,
        measured: np.ndarray,
        wrist_pos: np.ndarray,
        wrist_quat_wxyz: np.ndarray,
    ):
        pose = solver.eef_pose(solver.measured_reference(measured))
        self.workspace = solver.workspace
        if (pose.p < self.workspace[:, 0] - 1e-9).any() or (pose.p > self.workspace[:, 1] + 1e-9).any():
            raise StartPoseRejected("实测末端超出允许的起点范围；请手动就位或调整范围后重试")
        self.config = config
        self.rotation = rotation
        self.wrist_origin = wrist_pos.copy()
        self.eef_origin = pose.p
        wrist_rotation = Rotation.from_quat(wrist_quat_wxyz[WXYZ_TO_XYZW])
        self.rotation_right = (rotation * wrist_rotation).inv() * Rotation.from_quat(pose.q[WXYZ_TO_XYZW])
        self.previous = pose

    def target(self, wrist_pos, wrist_quat_wxyz, *, control_ns, timing=None) -> tuple[Pose, np.ndarray]:
        """位置先投影再做 EMA，并返回本拍超出工作空间的位移。"""
        previous = self.previous
        desired_position = self.eef_origin + self.config.vr_pos_scale * self.rotation.apply(
            wrist_pos - self.wrist_origin
        )
        if not np.isfinite(desired_position).all():
            raise ValueError("VR mapped position must be finite")
        position = np.clip(desired_position, self.workspace[:, 0], self.workspace[:, 1])
        rotation = self.rotation * Rotation.from_quat(wrist_quat_wxyz[WXYZ_TO_XYZW]) * self.rotation_right
        previous_rotation = Rotation.from_quat(previous.q[WXYZ_TO_XYZW])
        relative = previous_rotation.inv() * rotation
        smoothed = previous_rotation * Rotation.from_rotvec(self.config.ema_alpha_rot * relative.as_rotvec())
        alpha_pos = self.config.ema_alpha_pos
        filtered = alpha_pos * position + (1.0 - alpha_pos) * previous.p
        target = Pose(np.clip(filtered, *self.workspace.T), smoothed.as_quat()[XYZW_TO_WXYZ])
        if timing is not None:
            timing.add(
                "eef_intent",
                control_ns=control_ns,
                desired_position_m=desired_position,
                bounded_position_m=position,
                desired_quat_wxyz=rotation.as_quat()[XYZW_TO_WXYZ],
                filtered_position_m=target.p,
                filtered_quat_wxyz=target.q,
            )
        return target, desired_position - position

    def accept(self, pose: Pose, discarded_position_m: np.ndarray) -> None:
        # 忘掉被裁掉的平移，手势反向时从工作空间边沿立即响应。
        self.eef_origin = self.eef_origin - discarded_position_m
        self.previous = pose


class VRController:
    def __init__(
        self,
        runtime: RealConfig,
        vr_to_robot_rot: np.ndarray,
        *,
        control_hz: float | None = None,
        solver: IKSolver | None = None,
        timing=None,
        on_secondary_interrupt: Callable[[], None] | None = None,
    ):
        # DAgger 接管沿用策略频率，末端策略还可以共用 IK 求解器。
        self.config = runtime.teleop if control_hz is None else replace(runtime.teleop, control_hz=control_hz)
        self.period_ns = self.config.validate()
        runtime.vr.validate()
        self.rotation = Rotation.from_matrix(vr_to_robot_rot)
        self.solver = solver if solver is not None else IKSolver(runtime)
        self.hand_retargeter = None
        if runtime.hand.enabled:
            from dexmani_real.retargeting.solver import HandRetargeter

            self.hand_retargeter = HandRetargeter(runtime.hand_retargeting, runtime.hand)
        self.timing = timing
        self.on_secondary_interrupt = on_secondary_interrupt
        self.wrist: WristMapping | None
        self.ik_reference: IKReference | None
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
        self.wrist = None
        self.ik_reference = None
        if self.hand_retargeter is not None:
            self.hand_retargeter.clear()

    def reset(self, row, *, hand_target=None, relative_hand_reference=None):
        wrist = WristMapping(
            self.solver, self.config, self.rotation, row.arm["qpos"][0], row.vr["wrist_pos"], row.vr["wrist_quat_wxyz"]
        )
        relative_anchor = None
        retargeter = self.hand_retargeter
        if retargeter is not None:
            if relative_hand_reference is not None:
                initial = relative_hand_reference
                robot_q = hand_reference_from_feedback(row.hand["qpos"][0], *retargeter.limits.T)
                relative_anchor = HandAnchor(robot_q, initial, PalmLandmarks(row.vr["landmarks"]).points)
            else:
                initial = row.hand["qpos"][0] if hand_target is None else hand_target
            try:
                retargeter.reset(initial_qpos=initial, timestamp_ns=row.observation_timestamp_ns)
            except HandTargetRejected as exc:
                raise StartPoseRejected(f"手部实测参考不满足要求，请先就位后再次按 B。{exc}") from exc

        # 两侧起点均可用后再启用这组映射。
        self.wrist = wrist
        self.relative_hand_anchor = relative_anchor
        self.ik_reference = None

    @contextmanager
    def _solver_trace(self, event, **fields):
        """一次实际求解对应一条记录，失败时保留求解器的原始异常。"""
        if self.timing is None:
            yield None
            return
        fields["timestamp_ns"] = time.monotonic_ns()
        try:
            yield fields
        except BaseException as exc:
            with optional_diagnostic(event, on_secondary_interrupt=self.on_secondary_interrupt):
                fields["finished_ns"] = time.monotonic_ns()
                fields["rejection_reason"] = str(exc) or type(exc).__name__
                self.timing.add(event, **fields)
            raise
        self.timing.add(event, finished_ns=time.monotonic_ns(), **fields)

    def compute_target(self, row, *, control_ns: int) -> VRTarget:
        step = self.solver.prepare_step(
            self.ik_reference, row.arm["qpos"][0], control_ns=control_ns, period_s=1 / self.config.control_hz
        )
        if self.wrist is None:
            raise RuntimeError("VR wrist mapping requires a reset anchor")
        target, discarded_position_m = self.wrist.target(
            row.vr["wrist_pos"], row.vr["wrist_quat_wxyz"], control_ns=row.control_timestamp_ns, timing=self.timing
        )
        hand = retarget_qpos = filter_state = None
        retargeter = self.hand_retargeter
        if retargeter is not None:
            anchor = self.relative_hand_anchor
            with self._solver_trace("hand_retarget", control_ns=row.control_timestamp_ns, succeeded=False) as trace:
                retarget_qpos, reason, filter_state = retargeter.propose_target(
                    row.vr["landmarks"],
                    timestamp_ns=control_ns,
                    anchor=anchor,
                    filter_timestamp_ns=int(row.vr["landmarks_recv_ts_ns"]),
                    sequence_id=int(row.vr["landmarks_sequence_id"]),
                )
                hand = retarget_qpos
                if anchor is not None and hand is not None:
                    hand = np.clip(anchor.robot_qpos + (hand - anchor.human_qpos), *retargeter.limits.T)
                if trace is not None:
                    trace.update(succeeded=hand is not None, rejection_reason=reason)
            if hand is None:
                return VRTarget(None, reason, target, step.anchor, discarded_position_m, None)

        with self._solver_trace(
            "ik",
            control_ns=row.control_timestamp_ns,
            h_s=step.dt_s,
            reference_qpos=step.command,
            measured_qpos=step.measured,
            desired_position_m=target.p,
            desired_quat_wxyz=target.q,
            goal_qpos=None,
            ik_diagnostics=None,
        ) as trace:
            result = self.solver.solve(target, step, trace=trace is not None)
            if trace is not None:
                trace.update(goal_qpos=result.qpos, rejection_reason=result.reason, ik_diagnostics=result.diagnostics)
        return VRTarget(
            RobotCommand(result.qpos, hand) if result.qpos is not None else None,
            result.reason,
            target,
            step.anchor,
            discarded_position_m,
            retarget_qpos,
            filter_state if result.qpos is not None else None,
        )

    def commit(self, submission: CommandSubmission, target: VRTarget):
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
