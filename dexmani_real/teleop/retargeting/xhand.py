from math import isfinite
from typing import NamedTuple
import nlopt
import numpy as np
import pinocchio as pin
from dex_retargeting.optimizer import DexPilotOptimizer
from dex_retargeting.robot_wrapper import RobotWrapper
from qpsolvers import solve_qp
from qpsolvers.exceptions import QPError
from dexmani_real.configs.real import HandRetargetingConfig, XHandConfig
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.forward import xhand_joint_indices
from dexmani_real.teleop.retargeting import smoothing_gain
from dexmani_real.utils import reject_if

FINGER_STARTS = np.array(robot_model.XHAND_FINGER_OFFSETS[:-1])
JOINT_FINGER = np.repeat(np.arange(len(FINGER_STARTS)), robot_model.XHAND_FINGER_DOFS)

def smooth_finger_step(delta, sample_dt_s, max_step_rad, config: HandRetargetingConfig) -> np.ndarray:
    """同指关节共用平滑和限速系数，保持增量比例。"""
    if max_step_rad <= 0:
        return np.zeros_like(delta)

    peak_rad = np.maximum.reduceat(np.abs(delta), FINGER_STARTS)
    gain = smoothing_gain(peak_rad, sample_dt_s, config.min_cutoff_hz, config.beta_hz_per_rad)
    step_rad = max_step_rad * np.tanh(gain * peak_rad / max_step_rad)
    scale = np.divide(step_rad, peak_rad, out=np.zeros_like(peak_rad), where=peak_rad > 0)
    return scale[JOINT_FINGER] * delta

class DexPilotState(NamedTuple):
    """只在提交成功后沿用优化初值和捏合投影状态。"""

    seed: np.ndarray
    projected: np.ndarray

class GripAnchor(NamedTuple):
    """接管时固定指尖偏移，避免操作者的初始手形改变当前抓握。"""

    qpos: np.ndarray
    tip_offset_m: np.ndarray

class HandEstimate(NamedTuple):
    source_ns: int
    mapping: DexPilotState | GripAnchor

class XHandRetargeter:
    def __init__(self, config: HandRetargetingConfig, hand_config: XHandConfig):
        self.config = config
        self.max_joint_speed_rad_s = hand_config.max_joint_speed_rad_s

        self.limits = np.column_stack((hand_config.qpos_min_rad, hand_config.qpos_max_rad))
        inner_limits = self.limits + [config.joint_margin_rad, -config.joint_margin_rad]
        inner_limits[3, 0] = max(inner_limits[3, 0], 0.0)  # 食指内收止于中立位。
        self.inner_lower, self.inner_upper = inner_limits.T
        if (empty := self.inner_lower >= self.inner_upper).any():
            joint = robot_model.XHAND_SDK_JOINT_NAMES[empty.argmax()]
            raise ValueError(f"joint_margin_rad leaves no retargeting range for {joint}")

        model = RobotWrapper(str(robot_model.XHAND_RIGHT_URDF_PATH))
        joints = list(robot_model.XHAND_SDK_JOINT_NAMES)
        tips = list(robot_model.XHAND_FINGERTIP_LINK_NAMES)
        params = config.model_dump(include={"scaling", "project_dist", "escape_dist", "eta1"})
        self.solver = DexPilotOptimizer(model, joints, tips, "right_hand_link", **params)

        reject_if(
            not np.array_equal(self.solver.idx_pin2target, xhand_joint_indices(model.model))
            or len(self.solver.idx_pin2fixed),
            "XHand SDK/URDF joint mismatch",
        )
        self.solver.set_joint_limit(inner_limits, epsilon=0)

        self.sdk_to_urdf = np.argsort(self.solver.idx_pin2target)
        self.tip_ids = [model.model.getFrameId(name) for name in tips]
        self.grip_weight = config.grip_weight_m_per_rad**2

        # DexPilot 使用 21 点索引，输入只保留腕点和每隔 4 点的指尖。
        self.vector_start, self.vector_end = self.solver.target_link_human_indices // 4

        opt = self.solver.opt
        opt.set_ftol_abs(config.ftol_abs)
        opt.set_maxeval(config.max_evaluations)
        opt.set_maxtime(config.max_solve_time_s)

    def _absolute(self, tips: np.ndarray, previous: DexPilotState) -> DexPilotState:
        solver, opt = self.solver, self.solver.opt
        keypoints = np.vstack((np.zeros(3), tips))
        ref_vectors = keypoints[self.vector_end] - keypoints[self.vector_start]

        seed = np.clip(previous.seed, self.inner_lower, self.inner_upper)
        solver.projected[:] = previous.projected

        try:
            opt.set_min_objective(solver.get_objective_function(ref_vectors, np.empty(0), seed))
            qpos = opt.optimize(seed)
        except (nlopt.RoundoffLimited, nlopt.ForcedStop, RuntimeError) as exc:
            raise robot_model.HandTargetRejected(f"DexPilot failed: {exc}") from exc

        # 优化失败时可能返回初值，不能只凭关节角判断收敛。
        status = opt.last_optimize_result()
        if not nlopt.SUCCESS <= status <= nlopt.XTOL_REACHED or not isfinite(opt.last_optimum_value()):
            raise robot_model.HandTargetRejected(f"DexPilot did not converge (status {status})")
        return DexPilotState(robot_model.validate_hand_target(qpos, *self.limits.T), solver.projected.copy())

    def _fingertips(self, qpos: np.ndarray) -> np.ndarray:
        robot = self.solver.robot
        pin.computeJointJacobians(robot.model, robot.data, qpos[self.sdk_to_urdf])
        return np.array([
            pin.updateFramePlacement(robot.model, robot.data, tip_id).translation
            for tip_id in self.tip_ids
        ])

    def _relative_step(self, tips, anchor: GripAnchor, qpos, lower, upper):
        target_m = anchor.tip_offset_m + self.config.scaling * tips
        error_m = target_m - self._fingertips(qpos)

        # 复用 _fingertips 更新的雅可比，列顺序须与 SDK 关节一致。
        robot = self.solver.robot
        jac = np.vstack([
            pin.getFrameJacobian(robot.model, robot.data, tip_id, pin.LOCAL_WORLD_ALIGNED)[:3]
            for tip_id in self.tip_ids
        ])[:, self.solver.idx_pin2target]

        # 各指独立计算 LM 阻尼，抓握正则项始终指向接管时的关节角。
        damping = (error_m * error_m).sum(axis=1)[JOINT_FINGER]
        hessian = jac.T @ jac + np.diag(damping + self.grip_weight)
        gradient = self.grip_weight * (qpos - anchor.qpos) - jac.T @ error_m.ravel()

        try:
            step = solve_qp(
                hessian, gradient,
                lb=lower - qpos,
                ub=upper - qpos,
                solver="daqp",
                primal_tol=1e-10,
            )
        except QPError as exc:
            raise robot_model.HandTargetRejected(f"XHand IK failed: {exc}") from exc
        reject_if(step is None, "XHand IK infeasible", robot_model.HandTargetRejected)
        return step

    def start(
        self, measured: np.ndarray, source_ns: int, period_s: float,
        *, anchor: np.ndarray | None,
    ) -> tuple[np.ndarray, HandEstimate]:
        """普通示教允许一拍内就位，接管必须原位保持抓握。"""
        max_step_rad = (
            self.max_joint_speed_rad_s * period_s
            if anchor is None else robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD
        )
        target = robot_model.hand_target_from_feedback(measured, *self.limits.T, max_step_rad=max_step_rad)

        mapping: DexPilotState | GripAnchor
        if anchor is None:
            mapping = DexPilotState(target, np.zeros_like(self.solver.projected))
        else:
            mapping = GripAnchor(target, self._fingertips(target) - self.config.scaling * anchor)
        return target, HandEstimate(source_ns, mapping)

    def propose_target(
        self,
        tips: np.ndarray,
        reference,
        source_ns: int,
        timestamp_ns: int,
        period_s: float,
    ) -> tuple[np.ndarray, HandEstimate]:
        submission, previous = reference
        last_qpos = submission.command.hand_qpos
        reply_ns = submission.hand_write.reply_ns
        reject_if(timestamp_ns < reply_ns, "hand computation time moved backwards")

        # 以已提交位置为准，允许从限位余量区退回，不能继续向外走。
        lower = np.minimum(last_qpos, self.inner_lower)
        upper = np.maximum(last_qpos, self.inner_upper)

        mapping = previous.mapping
        if isinstance(mapping, GripAnchor):
            delta = self._relative_step(tips, mapping, last_qpos, lower, upper)
        else:
            mapping = self._absolute(tips, mapping)
            delta = mapping.seed - last_qpos

        # 源样本间隔决定滤波增益，距 SDK 回执的时间决定本拍可走的角度。
        sample_dt_s = (source_ns - previous.source_ns) * 1e-9
        command_dt_s = min(period_s, (timestamp_ns - reply_ns) * 1e-9)
        max_step_rad = self.max_joint_speed_rad_s * command_dt_s
        step = smooth_finger_step(delta, sample_dt_s, max_step_rad, self.config)
        target = np.clip(last_qpos + step, lower, upper)
        return target, HandEstimate(source_ns, mapping)
