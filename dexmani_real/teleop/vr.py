"""VR 锚点映射、手部重定向与提交后的位姿平滑。"""

import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import version
from typing import cast

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.control.actions import ActionResult, StartPoseRejected
from dexmani_real.control.ik import IKReference, prepare_reference
from dexmani_real.geometry.pose import (
    WXYZ_TO_XYZW,
    XYZW_TO_WXYZ,
    Pose,
)
from dexmani_real.robot.commands import hand_reference_from_feedback
from dexmani_real.teleop.retargeting.filtering import HandLandmarkFilterState
from dexmani_real.teleop.retargeting.landmarks import prepare_landmarks
from dexmani_real.utils.timing import optional_diagnostic


@dataclass(frozen=True)
class VRTarget:
    action: ActionResult
    ik_anchor: np.ndarray
    discarded_position_m: np.ndarray
    retarget_qpos: np.ndarray | None
    filter_state: HandLandmarkFilterState | None = None


class VRController:
    def __init__(self, action_mapper, hand_retargeter, config, vr_to_robot_rot, *, timing=None):
        self.action_mapper = action_mapper
        self.hand_retargeter = hand_retargeter
        self.config = config
        self.rotation = Rotation.from_matrix(vr_to_robot_rot)
        self.timing = timing
        self.anchor: tuple[np.ndarray, np.ndarray, Rotation] | None
        self.clear()

    def recording_parameters(self):
        retargeter = self.hand_retargeter
        calibration = retargeter.calibration
        return {
            "teleop": asdict(self.config),
            "vr_to_robot_rotation": self.rotation.as_matrix().tolist(),
            "hand_retargeting": asdict(retargeter.config),
            "dex_retargeting_version": version("dex-retargeting"),
            "hand_retargeting_calibration": {
                "bone_lengths": calibration.bone_lengths.tolist(), "palm_width": calibration.palm_width,
            },
        }

    def clear(self):
        self.relative_hand_anchor = None
        self.anchor = None
        self.ik_reference = None
        self.previous_eef_target = None
        if self.hand_retargeter is not None:
            self.hand_retargeter.reset_landmark_filter()

    def reset(self, row, *, hand_target=None, relative_hand_reference=None):
        self.clear()
        arm_qpos = self.action_mapper.solver.measured_reference(row.arm["qpos"][0])
        pose = self.action_mapper.solver.compute_eef_pose_base(arm_qpos)
        workspace = self.action_mapper.solver.workspace
        if (pose.p < workspace[:, 0] - 1e-9).any() or (pose.p > workspace[:, 1] + 1e-9).any():
            raise StartPoseRejected("实测末端超出允许的起点范围；请手动就位或调整范围后重试")
        eef_rotation = Rotation.from_quat(pose.q[WXYZ_TO_XYZW])
        wrist_rotation = Rotation.from_quat(row.vr["wrist_quat_wxyz"][WXYZ_TO_XYZW])
        # R_target = A W (A W0)^-1 E0，初始腕姿态映射到实测 EEF 姿态。
        rotation_right = (self.rotation * wrist_rotation).inv() * eef_rotation
        if self.hand_retargeter is not None:
            initial = row.hand["qpos"][0] if hand_target is None else hand_target
            if relative_hand_reference is not None:
                initial = relative_hand_reference
                robot_q = hand_reference_from_feedback(row.hand["qpos"][0], *self.hand_retargeter.limits.T)
                self.relative_hand_anchor = robot_q, initial, prepare_landmarks(row.vr["landmarks"])
            self.hand_retargeter.reset(
                initial_qpos=initial,
                timestamp_ns=row.observation_timestamp_ns,
            )

        # 所有初始化成功后才发布新锚点；首帧 EMA 从同一个实测 FK 位姿开始。
        self.anchor = row.vr["wrist_pos"].copy(), pose.p, rotation_right
        self.previous_eef_target = pose

    def _wrist_target(self, wrist_pos, wrist_quat_wxyz, *, control_ns) -> tuple[Pose, np.ndarray]:
        """位置先投影再做 EMA，并返回本拍超出工作空间的位移。"""
        previous = self.previous_eef_target
        if self.anchor is None or previous is None:
            raise RuntimeError("VR wrist mapping requires a reset anchor")
        wrist_origin, eef_origin, rotation_right = self.anchor
        desired_position = eef_origin + self.config.vr_pos_scale * self.rotation.apply(wrist_pos - wrist_origin)
        if not np.isfinite(desired_position).all():
            raise ValueError("VR mapped position must be finite")
        workspace = self.action_mapper.solver.workspace
        position = np.clip(desired_position, workspace[:, 0], workspace[:, 1])
        rotation = self.rotation * Rotation.from_quat(wrist_quat_wxyz[WXYZ_TO_XYZW]) * rotation_right
        previous_rotation = Rotation.from_quat(previous.q[WXYZ_TO_XYZW])
        relative = previous_rotation.inv() * rotation
        smoothed = previous_rotation * Rotation.from_rotvec(self.config.ema_alpha_rot * relative.as_rotvec())
        alpha_pos = self.config.ema_alpha_pos
        target = Pose(alpha_pos * position + (1.0 - alpha_pos) * previous.p, smoothed.as_quat()[XYZW_TO_WXYZ])
        if self.timing is not None:
            self.timing.add(
                "eef_intent",
                control_ns=control_ns,
                desired_position_m=desired_position,
                bounded_position_m=position,
                desired_quat_wxyz=rotation.as_quat()[XYZW_TO_WXYZ],
                filtered_position_m=target.p,
                filtered_quat_wxyz=target.q,
            )
        return target, desired_position - position

    @contextmanager
    def _solver_timing(self, event, on_secondary_interrupt, **fields):
        """正常诊断失败交给控制循环。求解已失败时保留求解首错。"""
        if self.timing is None:
            yield fields
            return
        started = time.monotonic_ns()
        try:
            yield fields
        except BaseException as exc:
            with optional_diagnostic(event, on_secondary_interrupt=on_secondary_interrupt):
                fields["rejection_reason"] = str(exc)
                self.timing.add(event, timestamp_ns=started, finished_ns=time.monotonic_ns(), **fields)
            raise
        self.timing.add(event, timestamp_ns=started, finished_ns=time.monotonic_ns(), **fields)

    def compute_target(
        self, row, *, control_ns: int, on_secondary_interrupt: Callable[[], None],
    ) -> VRTarget:
        reference = prepare_reference(
            self.action_mapper.solver, self.ik_reference, row.arm["qpos"][0],
            control_ns=control_ns,
            period_s=1 / self.config.control_hz,
        )
        measured, command, anchor, h = reference
        target, discarded_position_m = self._wrist_target(
            row.vr["wrist_pos"], row.vr["wrist_quat_wxyz"],
            control_ns=row.control_timestamp_ns,
        )
        hand = retarget_qpos = filter_state = None
        retargeter = self.hand_retargeter
        if retargeter is not None:
            with self._solver_timing(
                "hand_retarget", on_secondary_interrupt, control_ns=row.control_timestamp_ns, succeeded=False,
            ) as trace:
                relative = self.relative_hand_anchor
                retarget_qpos, reason, filter_state = retargeter.propose_target(
                    row.vr["landmarks"], timestamp_ns=control_ns,
                    anchor=None if relative is None else (relative[1], relative[2]),
                    filter_timestamp_ns=int(row.vr["landmarks_recv_ts_ns"]),
                    sequence_id=int(row.vr["landmarks_sequence_id"]),
                )
                hand = retarget_qpos
                if relative is not None and hand is not None:
                    robot_origin, human_origin, _ = relative
                    hand = np.clip(robot_origin + (hand - human_origin), *retargeter.limits.T)
                trace.update(succeeded=hand is not None, rejection_reason=reason)
            if hand is None:
                return VRTarget(ActionResult(None, None, reason), anchor, discarded_position_m, None)

        with self._solver_timing(
            "ik", on_secondary_interrupt, control_ns=row.control_timestamp_ns,
            desired_position_m=target.p, desired_quat_wxyz=target.q, h_s=h,
            reference_qpos=command, measured_qpos=measured, goal_qpos=None,
        ) as trace:
            result = self.action_mapper.map_eef(target, hand, reference)
            trace.update(goal_qpos=result.arm_qpos, rejection_reason=result.rejection_reason)
        return VRTarget(result, anchor, discarded_position_m, retarget_qpos,
                        filter_state if result.arm_qpos is not None else None)

    def commit(self, command, target: VRTarget, *, arm_published_ns, submit_end_ns):
        accepted = target.action.arm_qpos is not None
        if self.hand_retargeter is not None:
            # 普通遥操作拒解时可以重新提交上一条完整命令。
            q = target.retarget_qpos if accepted else command.hand_qpos
            self.hand_retargeter.commit(
                q,
                timestamp_ns=submit_end_ns,
                accept_filter_state=target.filter_state is not None,
                filter_state=target.filter_state,
            )
        self.ik_reference = IKReference(command.arm_qpos, target.ik_anchor, arm_published_ns)
        if accepted and target.action.eef_pose is not None:
            # 忘掉新目标被裁掉的平移，手势反向时从工作空间边沿立即响应。
            wrist_origin, eef_origin, rotation_right = cast(
                tuple[np.ndarray, np.ndarray, Rotation], self.anchor,
            )
            self.anchor = wrist_origin, eef_origin - target.discarded_position_m, rotation_right
            self.previous_eef_target = target.action.eef_pose
