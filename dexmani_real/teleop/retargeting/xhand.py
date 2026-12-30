from math import isfinite, pi
from typing import NamedTuple
import nlopt
import numpy as np
from dex_retargeting.optimizer import DexPilotOptimizer
from dex_retargeting.robot_wrapper import RobotWrapper
from dexmani_real.configs.real import HandRetargetingConfig, XHandConfig
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.forward import xhand_joint_indices
from dexmani_real.utils import reject_if

FINGER_STARTS = np.array(robot_model.XHAND_FINGER_OFFSETS[:-1])
JOINT_FINGER = np.repeat(np.arange(len(FINGER_STARTS)), robot_model.XHAND_FINGER_DOFS)

def limit_finger_step(delta, max_step_rad):
    """同指关节共用缩放系数，避免逐关节限速改变增量比例。"""
    peak_rad = np.maximum.reduceat(np.abs(delta), FINGER_STARTS)
    scale = np.zeros_like(peak_rad)
    if max_step_rad > 0:
        limited_rad = max_step_rad * np.tanh(peak_rad / max_step_rad)
        np.divide(limited_rad, peak_rad, out=scale, where=peak_rad > 0)
    return scale[JOINT_FINGER] * delta

class HandEstimate(NamedTuple):
    """求解、滤波和相对映射的候选状态。首帧用起点初始化两条关节历史。"""

    seed: np.ndarray
    filtered_qpos: np.ndarray
    source_ns: int
    offset: np.ndarray | None
    projected: np.ndarray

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

        # DexPilot 使用 21 点手形的索引，腕点和五个指尖恰好每隔 4 点。
        self.vector_start, self.vector_end = self.solver.target_link_human_indices // 4

        opt = self.solver.opt
        opt.set_ftol_abs(config.ftol_abs)
        opt.set_maxeval(config.max_evaluations)
        opt.set_maxtime(config.max_solve_time_s)

    def _solve(self, tips, seed, projected):
        solver, opt = self.solver, self.solver.opt
        keypoints = np.vstack((np.zeros(3), tips))
        ref_vectors = keypoints[self.vector_end] - keypoints[self.vector_start]

        seed = np.clip(seed, self.inner_lower, self.inner_upper)
        solver.projected[:] = projected

        try:
            # 直接检查 NLopt 终止码，避免库在失败时把 warm start 当成有效解。
            opt.set_min_objective(solver.get_objective_function(ref_vectors, np.empty(0), seed))
            qpos = opt.optimize(seed)
        except (nlopt.RoundoffLimited, nlopt.ForcedStop, RuntimeError) as exc:
            raise robot_model.HandTargetRejected(f"DexPilot failed: {exc}") from exc

        status = opt.last_optimize_result()
        if not nlopt.SUCCESS <= status <= nlopt.XTOL_REACHED or not isfinite(opt.last_optimum_value()):
            raise robot_model.HandTargetRejected(f"DexPilot did not converge (status {status})")
        return robot_model.validate_hand_target(qpos, *self.limits.T), solver.projected.copy()

    def propose_start(self, measured, source_ns, period_s, *, anchor):
        """普通示教允许一拍内就位，接管必须原位保持抓握。"""
        budget_rad = (
            self.max_joint_speed_rad_s * period_s
            if anchor is None
            else robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD
        )
        target = robot_model.hand_target_from_feedback(measured, *self.limits.T, max_step_rad=budget_rad)

        projected = np.zeros_like(self.solver.projected)
        offset = None
        if anchor is not None:
            # 避免接管瞬间跳到人手姿态对应的绝对解。
            anchor_qpos, projected = self._solve(anchor, target, projected)
            offset = target - anchor_qpos
        return target, HandEstimate(target, target, source_ns, offset, projected)

    def propose_target(self, tips, reference, source_ns, timestamp_ns, period_s):
        """候选解只有在臂手联合提交成功后才进入滤波历史。"""
        submission, previous = reference
        last_qpos = submission.command.hand_qpos
        reply_ns = submission.hand_write.reply_ns
        reject_if(timestamp_ns < reply_ns, "hand computation time moved backwards")

        # 只允许保持或退出已提交位置所在的余量区，退回后不能再次越过。
        lower = np.minimum(last_qpos, self.inner_lower)
        upper = np.maximum(last_qpos, self.inner_upper)

        desired, projected = self._solve(tips, previous.seed, previous.projected)
        seed = desired
        if previous.offset is not None:
            # 接管时固定 DexPilot 正则起点，防止静止漂移。
            seed = previous.seed
            desired = desired + previous.offset

        # 滤波跟随 VR 样本时钟，限速从上次 SDK 回执算起，丢帧不积攒速度预算。
        sample_dt_s = (source_ns - previous.source_ns) * 1e-9
        gain = -np.expm1(-2 * pi * self.config.low_pass_cutoff_hz * sample_dt_s)
        filtered = previous.filtered_qpos + gain * (np.clip(desired, lower, upper) - previous.filtered_qpos)

        command_dt_s = min(period_s, (timestamp_ns - reply_ns) * 1e-9)
        delta = limit_finger_step(filtered - last_qpos, self.max_joint_speed_rad_s * command_dt_s)
        target = np.clip(last_qpos + delta, lower, upper)
        return target, HandEstimate(seed, filtered, source_ns, previous.offset, projected)
