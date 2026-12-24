"""XHand 的 DexPilot 向量重定向。候选状态只在臂手联合提交后生效。"""

from dataclasses import dataclass
from math import isfinite, pi

import nlopt
import numpy as np
from dex_retargeting.optimizer import DexPilotOptimizer
from dex_retargeting.robot_wrapper import RobotWrapper

from dexmani_real.configs.real import HandRetargetingConfig, XHandConfig
from dexmani_real.kinematics import robot_model

FINGER_STARTS = np.array([finger.start for finger in robot_model.XHAND_FINGERS])
JOINT_FINGER = np.repeat(np.arange(len(FINGER_STARTS)), robot_model.XHAND_FINGER_DOFS)


@dataclass(frozen=True, slots=True)
class HandEstimate:
    """求解、滤波和相对映射的候选状态。首帧用起点初始化两条关节历史。"""

    seed: np.ndarray
    filtered_qpos: np.ndarray
    source_ns: int
    offset: np.ndarray | None
    projected: np.ndarray


@dataclass(frozen=True, slots=True)
class HandReference:
    """已提交目标按 SDK 回包计时，手形估计按 VR 样本计时。"""

    command: np.ndarray
    reply_ns: int
    estimate: HandEstimate


class XHandRetargeter:
    def __init__(self, config: HandRetargetingConfig, hand_config: XHandConfig):
        self.config = config
        self.max_joint_speed_rad_s = hand_config.max_joint_speed_rad_s
        self.limits = np.column_stack((hand_config.qpos_min_rad, hand_config.qpos_max_rad))
        self.inner_lower = self.limits[:, 0] + config.joint_margin_rad
        self.inner_upper = self.limits[:, 1] - config.joint_margin_rad
        self.inner_lower[3] = max(self.inner_lower[3], 0.0)  # 食指内收止于中立位。
        empty = self.inner_lower >= self.inner_upper
        if empty.any():
            joint = robot_model.XHAND_SDK_JOINT_NAMES[empty.argmax()]
            raise ValueError(f"joint_margin_rad leaves no retargeting range for {joint}")
        self.solver = DexPilotOptimizer(
            RobotWrapper(str(robot_model.XHAND_RIGHT_URDF_PATH)),
            list(robot_model.XHAND_SDK_JOINT_NAMES),
            list(robot_model.XHAND_FINGERTIP_LINK_NAMES),
            "right_hand_link",
            scaling=config.scaling,
            project_dist=config.project_dist,
            escape_dist=config.escape_dist,
            eta1=config.eta1,
        )
        if sorted(self.solver.idx_pin2target) != list(range(robot_model.HAND_DOF)) or len(self.solver.idx_pin2fixed):
            raise ValueError("XHand SDK and URDF joints do not match")
        self.solver.set_joint_limit(np.column_stack((self.inner_lower, self.inner_upper)), epsilon=0)
        self.vector_start, self.vector_end = self.solver.target_link_human_indices // 4
        opt = self.solver.opt
        opt.set_ftol_abs(config.ftol_abs)
        opt.set_maxeval(config.max_evaluations)
        opt.set_maxtime(config.max_solve_time_s)

    @staticmethod
    def solver_metadata():
        return {
            "name": "dex-retargeting 0.4.6 DexPilot",
            "urdf": robot_model.XHAND_RIGHT_URDF_PATH.name,
            "feedback_tolerance_rad": robot_model.XHAND_FEEDBACK_TOLERANCE_RAD,
            "joint_roundoff_rad": robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD,
            "relative_anchor": "measured_seed_joint_offset",
        }

    def _solve(self, tips, seed, projected):
        solver = self.solver
        # Unitree 的点对索引。掌系只保留腕根与五个指尖，SDK 顺序已由目标关节名指定。
        points = np.vstack((np.zeros(3), tips))
        vectors = points[self.vector_end] - points[self.vector_start]
        seed = np.clip(seed, self.inner_lower, self.inner_upper)
        solver.projected[:] = projected
        opt = solver.opt
        try:
            # 直接检查 NLopt 终止码，避免库在失败时把 warm start 当成有效解。
            opt.set_min_objective(solver.get_objective_function(vectors, np.empty(0), seed))
            q = opt.optimize(seed)
        except (nlopt.RoundoffLimited, nlopt.ForcedStop, RuntimeError) as exc:
            raise robot_model.HandTargetRejected(f"DexPilot failed: {exc}") from exc
        status = opt.last_optimize_result()
        if not nlopt.SUCCESS <= status <= nlopt.XTOL_REACHED or not isfinite(opt.last_optimum_value()):
            raise robot_model.HandTargetRejected(f"DexPilot did not converge (status {status})")
        return robot_model.validate_hand_target(q, *self.limits.T), solver.projected.copy()

    def propose_start(self, measured, *, source_ns, period_s, anchor):
        """首拍只建立起点。普通示教允许一拍内就位，接管必须能原位保持实测抓握。"""
        budget = self.max_joint_speed_rad_s * period_s if anchor is None else robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD
        target = robot_model.hand_target_from_feedback(measured, *self.limits.T, max_step_rad=budget)
        projected = np.zeros_like(self.solver.projected)
        offset = None
        if anchor is not None:
            raw, projected = self._solve(anchor, target, projected)
            offset = target - raw
        return target, HandEstimate(target, target, source_ns, offset, projected)

    def propose_target(self, tips, *, reference, source_ns, timestamp_ns, period_s):
        """从已校验的人手观测求解。候选解只有在联合提交成功后才进入滤波历史。"""
        if reference is None:
            raise RuntimeError("hand tracking requires a committed start")
        last_command, previous = reference.command, reference.estimate
        if timestamp_ns < reference.reply_ns:
            raise ValueError("hand computation time moved backwards")
        if source_ns <= previous.source_ns:
            raise ValueError("landmark sample time must advance")

        # 只允许保持或退出已提交位置所在的余量区，退回后不能再次越过。
        lower = np.minimum(last_command, self.inner_lower)
        upper = np.maximum(last_command, self.inner_upper)
        # DexPilot 的正则项依赖求解起点。接管段固定为实测零点，否则操作者静止时也会发生漂移。
        solution, projected = self._solve(tips, previous.seed, previous.projected)
        seed, desired = (solution, solution) if previous.offset is None else (previous.seed, solution + previous.offset)
        dt = (source_ns - previous.source_ns) * 1e-9
        gain = -np.expm1(-2 * pi * self.config.low_pass_cutoff_hz * dt)
        desired = np.clip(desired, lower, upper)
        filtered = previous.filtered_qpos + gain * (desired - previous.filtered_qpos)

        # 每指按最大关节增量等比限速。tanh 在速度边界前平滑减速，丢帧不积攒预算。
        step = self.max_joint_speed_rad_s * min(period_s, (timestamp_ns - reference.reply_ns) * 1e-9)
        change = filtered - last_command
        peak = np.maximum.reduceat(np.abs(change), FINGER_STARTS)
        gain = np.zeros_like(peak)
        if step > 0:
            np.divide(step * np.tanh(peak / step), peak, out=gain, where=peak > 0)
        target = np.clip(last_command + gain[JOINT_FINGER] * change, lower, upper)
        return target, HandEstimate(seed, filtered, source_ns, previous.offset, projected)

    @staticmethod
    def next_reference(previous, qpos, *, timestamp_ns, estimate):
        if previous is not None and timestamp_ns < previous.reply_ns:
            raise ValueError("committed hand time moved backwards")
        if estimate is None:
            # 拒解后重发只推进设备时间，不把拒解的 VR 样本写入滤波历史。
            if previous is None:
                raise ValueError("cannot resend before a committed hand target")
            estimate = previous.estimate
        return HandReference(qpos, timestamp_ns, estimate)
