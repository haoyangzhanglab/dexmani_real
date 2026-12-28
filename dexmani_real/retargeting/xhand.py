from math import isfinite, pi
from typing import NamedTuple
import nlopt
import numpy as np
from dex_retargeting.optimizer import DexPilotOptimizer
from dex_retargeting.robot_wrapper import RobotWrapper
from dexmani_real.configs.real import HandRetargetingConfig, XHandConfig
from dexmani_real.kinematics import robot_model
from dexmani_real.utils import reject_if

FINGER_STARTS = np.array(robot_model.XHAND_FINGER_OFFSETS[:-1])
JOINT_FINGER = np.repeat(np.arange(len(FINGER_STARTS)), robot_model.XHAND_FINGER_DOFS)

def limit_finger_step(delta, max_step_rad):
    """每指按最大关节增量等比缩放，接近速度上限时平滑减速。"""
    peak = np.maximum.reduceat(np.abs(delta), FINGER_STARTS)
    scale = np.zeros_like(peak)
    if max_step_rad > 0:
        limited = max_step_rad * np.tanh(peak / max_step_rad)
        np.divide(limited, peak, out=scale, where=peak > 0)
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
        self.config, self.max_joint_speed_rad_s = config, hand_config.max_joint_speed_rad_s
        self.limits = np.column_stack((hand_config.qpos_min_rad, hand_config.qpos_max_rad))
        self.inner_lower, self.inner_upper = (self.limits + [config.joint_margin_rad, -config.joint_margin_rad]).T
        self.inner_lower[3] = max(self.inner_lower[3], 0.0)  # 食指内收止于中立位。
        if (empty := self.inner_lower >= self.inner_upper).any():
            joint = robot_model.XHAND_SDK_JOINT_NAMES[empty.argmax()]
            raise ValueError(f"joint_margin_rad leaves no retargeting range for {joint}")

        model = RobotWrapper(str(robot_model.XHAND_RIGHT_URDF_PATH))
        joints, tips = list(robot_model.XHAND_SDK_JOINT_NAMES), list(robot_model.XHAND_FINGERTIP_LINK_NAMES)
        params = config.model_dump(include={"scaling", "project_dist", "escape_dist", "eta1"})
        self.solver = DexPilotOptimizer(model, joints, tips, "right_hand_link", **params)
        ids = sorted(self.solver.idx_pin2target)
        reject_if(
            ids != list(range(robot_model.HAND_DOF)) or len(self.solver.idx_pin2fixed),
            "XHand SDK/URDF joint mismatch",
        )
        self.solver.set_joint_limit(np.column_stack((self.inner_lower, self.inner_upper)), epsilon=0)

        # DexPilot 的腕和指尖索引为 0、4、8、12、16、20，除以 4 对应压缩后的六点。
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
            q = opt.optimize(seed)
        except (nlopt.RoundoffLimited, nlopt.ForcedStop, RuntimeError) as exc:
            raise robot_model.HandTargetRejected(f"DexPilot failed: {exc}") from exc
        status = opt.last_optimize_result()
        if not nlopt.SUCCESS <= status <= nlopt.XTOL_REACHED or not isfinite(opt.last_optimum_value()):
            raise robot_model.HandTargetRejected(f"DexPilot did not converge (status {status})")
        return robot_model.validate_hand_target(q, *self.limits.T), solver.projected.copy()

    def propose_start(self, measured, source_ns, period_s, *, anchor):
        """首拍只建立起点。普通示教允许一拍内就位，接管必须能原位保持实测抓握。"""
        budget_rad = (
            self.max_joint_speed_rad_s * period_s
            if anchor is None else robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD
        )
        target = robot_model.hand_target_from_feedback(measured, *self.limits.T, max_step_rad=budget_rad)

        projected, offset = np.zeros_like(self.solver.projected), None
        if anchor is not None:
            # 让接管时的人手姿态对应当前抓握，避免切换瞬间跳到绝对解。
            anchor_q, projected = self._solve(anchor, target, projected)
            offset = target - anchor_q
        return target, HandEstimate(target, target, source_ns, offset, projected)

    def propose_target(self, tips, reference, source_ns, timestamp_ns, period_s):
        """从已校验的人手观测求解。候选解只有在联合提交成功后才进入滤波历史。"""
        submission, previous = reference
        last_command, reply_ns = submission.command.hand_qpos, submission.hand_write.reply_ns
        reject_if(timestamp_ns < reply_ns, "hand computation time moved backwards")

        # 只允许保持或退出已提交位置所在的余量区，退回后不能再次越过。
        lower, upper = np.minimum(last_command, self.inner_lower), np.maximum(last_command, self.inner_upper)
        desired, projected = self._solve(tips, previous.seed, previous.projected)
        seed = desired
        if previous.offset is not None:  # 接管时固定 DexPilot 正则起点，防静止漂移。
            seed = previous.seed
            desired = desired + previous.offset

        # 滤波跟随 VR 样本时钟，限速从上次 SDK 回执算起，丢帧不积攒速度预算。
        sample_dt = (source_ns - previous.source_ns) * 1e-9
        gain = -np.expm1(-2 * pi * self.config.low_pass_cutoff_hz * sample_dt)
        filtered = previous.filtered_qpos + gain * (np.clip(desired, lower, upper) - previous.filtered_qpos)

        command_dt = min(period_s, (timestamp_ns - reply_ns) * 1e-9)
        delta = limit_finger_step(filtered - last_command, self.max_joint_speed_rad_s * command_dt)
        target = np.clip(last_command + delta, lower, upper)
        return target, HandEstimate(seed, filtered, source_ns, previous.offset, projected)
