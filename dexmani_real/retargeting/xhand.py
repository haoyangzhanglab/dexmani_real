"""XHand 向量与手形联合重定向。求解、滤波和已确认的设备目标分开保存。"""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, pi

import nlopt
import numpy as np
import pinocchio as pin

from dexmani_real.configs.control.retargeting import HandRetargetingConfig
from dexmani_real.configs.devices.xhand import XHandConfig
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.forward import XHandKinematics
from dexmani_real.retargeting.hand_targets import OPPOSITION, HandTargets, RelativeAnchor, XHandGeometry, smoothstep
from dexmani_real.retargeting.landmarks import HandShape, tip_gaps

FINGER_STARTS = np.array([finger.start for finger in robot_model.XHAND_FINGERS])
JOINT_FINGER = np.repeat(np.arange(len(FINGER_STARTS)), robot_model.XHAND_FINGER_DOFS)
# 同一线性映射的前五行取腕尖向量，后四行取长指尖到拇指尖的差。转置将梯度汇回五指。
_TIPS = np.eye(len(FINGER_STARTS))
VECTOR_MAP = np.vstack((_TIPS, _TIPS[0] - _TIPS[1:]))


@dataclass(frozen=True, slots=True)
class HandEstimate:
    """求解、滤波和相对映射的候选状态。首帧用起点初始化两条关节历史。"""

    raw_qpos: np.ndarray
    filtered_qpos: np.ndarray
    source_ns: int
    anchor: RelativeAnchor | None


@dataclass(frozen=True, slots=True)
class HandReference:
    """已提交目标按 SDK 回包计时，手形估计按 VR 样本计时。"""

    command: np.ndarray
    reply_ns: int
    estimate: HandEstimate


class XHandRetargeter:
    def __init__(self, config: HandRetargetingConfig, hand_config: XHandConfig):
        config.validate()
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
        self.fk = XHandKinematics()
        self.geometry = XHandGeometry(self.fk, self.limits, pinch=config.pinch, pinch_enabled=config.pinch_weight > 0)
        self.direction_weight = config.direction_weight * self.fk.distal_lengths[:, None] ** 2
        self.opt = nlopt.opt(nlopt.LD_SLSQP, robot_model.HAND_DOF)
        self.opt.set_ftol_abs(config.ftol_abs)
        self.opt.set_maxeval(config.max_evaluations)
        self.opt.set_maxtime(config.max_solve_time_s)

    @staticmethod
    def solver_metadata() -> dict:
        """记录配置以外的模型、目标定义和反馈容差。"""
        return {
            "name": "XHand fingertip vectors + distal directions + posture + opposition",
            "urdf": robot_model.XHAND_RIGHT_URDF_PATH.name,
            "absolute_initial_target": "nearest_command_within_one_step",
            "feedback_tolerance_rad": robot_model.XHAND_FEEDBACK_TOLERANCE_RAD,
            "joint_roundoff_rad": robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD,
            "opposition_axis": OPPOSITION,
            "pinch_competition": "effective_distance",
        }

    def propose_start(
        self, measured: np.ndarray, *, source_ns: int, period_s: float, anchor: HandShape | None
    ) -> tuple[np.ndarray, HandEstimate]:
        """首拍只建立起点。普通示教允许一拍内就位，接管必须能原位保持实测抓握。"""
        budget = self.max_joint_speed_rad_s * period_s if anchor is None else robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD
        target = robot_model.hand_target_from_feedback(measured, *self.limits.T, max_step_rad=budget)
        relative = RelativeAnchor(self.geometry, anchor, measured) if anchor is not None else None
        return target, HandEstimate(target, target, source_ns, relative)

    def propose_target(
        self, hand: HandShape, *, reference: HandReference | None, source_ns: int, timestamp_ns: int, period_s: float
    ) -> tuple[np.ndarray, HandEstimate]:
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
        seed = np.clip(previous.raw_qpos, lower, upper)
        shape = self.geometry.targets(hand, previous.anchor)
        solution = self._solve(shape, seed, lower, upper)

        # 滤波按人手样本的间隔积分，下面的速度限制按 SDK 回包计时。
        dt = (source_ns - previous.source_ns) * 1e-9
        filtered = self._filter_joint_motion(previous, solution, shape.pinch, dt)

        # 每指按最大关节增量等比限速。tanh 在速度边界前平滑减速，丢帧不积攒预算。
        step = self.max_joint_speed_rad_s * min(period_s, (timestamp_ns - reference.reply_ns) * 1e-9)
        change = filtered - last_command
        peak = np.maximum.reduceat(np.abs(change), FINGER_STARTS)
        gain = np.zeros_like(peak)
        if step > 0:
            np.divide(step * np.tanh(peak / step), peak, out=gain, where=peak > 0)
        target = np.clip(last_command + gain[JOINT_FINGER] * change, lower, upper)
        return target, HandEstimate(solution, filtered, source_ns, previous.anchor)

    @staticmethod
    def next_reference(
        previous: HandReference | None, qpos: np.ndarray, *, timestamp_ns: int, estimate: HandEstimate | None
    ) -> HandReference:
        if previous is not None and timestamp_ns < previous.reply_ns:
            raise ValueError("committed hand time moved backwards")
        if estimate is None:
            # 拒解后重发只推进设备时间，不把拒解的 VR 样本写入滤波历史。
            if previous is None:
                raise ValueError("cannot resend before a committed hand target")
            estimate = previous.estimate
        return HandReference(qpos, timestamp_ns, estimate)

    def _solve(self, shape: HandTargets, seed: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """匹配指尖位置、对指向量和末节方向，同时约束关节姿态与帧间变化。"""
        self.opt.set_lower_bounds(lower)
        self.opt.set_upper_bounds(upper)
        try:
            self.opt.set_min_objective(self.build_objective(shape, seed))
            solution = self.opt.optimize(seed)
        except (nlopt.RoundoffLimited, nlopt.ForcedStop, RuntimeError) as exc:
            raise robot_model.HandTargetRejected(f"XHand SLSQP failed: {exc}") from exc
        status = self.opt.last_optimize_result()
        if not nlopt.SUCCESS <= status <= nlopt.XTOL_REACHED or not isfinite(self.opt.last_optimum_value()):
            raise robot_model.HandTargetRejected(f"XHand SLSQP did not converge (status {status})")
        return robot_model.validate_hand_target(solution, *self.limits.T)

    def build_objective(self, shape: HandTargets, seed: np.ndarray) -> Callable[[np.ndarray, np.ndarray], float]:
        """构造单帧的 SLSQP 损失。权重由目标手形决定，迭代中保持不变。

        回调接收关节向量和梯度缓冲。空缓冲只求损失，避免额外计算雅可比。
        """
        fk, config = self.fk, self.config
        delta = config.huber_delta_m
        # 拇指始终锚定。其余四指靠近拇指时，从跟随腕尖位置过渡到跟随对指向量。
        pinch = shape.pinch**2
        weights = np.concatenate(([1.0], 1.0 - pinch, config.pinch_weight * pinch))
        pose_weight = config.posture_scale_m_per_rad**2
        direction_weight = self.direction_weight
        # du = ω × u，半平方方向误差对角速度的导数为 u_ref × u。参考轴在迭代间不变。
        skew = np.array([pin.skew(d) for d in shape.directions * (direction_weight / delta)])

        def objective(q: np.ndarray, grad: np.ndarray) -> float:
            tips, axes, jac = fk.fingertip_poses(q, jacobians=bool(grad.size))
            error = VECTOR_MAP @ (tips - shape.vectors)
            distance = np.linalg.norm(error, axis=1)
            clipped = np.minimum(distance, delta)
            loss = (weights * clipped) @ (distance - 0.5 * clipped)
            loss += 0.5 * np.sum(direction_weight * (axes - shape.directions) ** 2)
            pose = q[2:] - shape.posture
            loss += 0.5 * pose_weight * (pose @ pose)
            change = q - seed
            if jac is not None:
                vector_grad = error * (weights / np.maximum(distance, delta))[:, None]
                tip_grad = VECTOR_MAP.T @ vector_grad
                grad[:] = np.einsum("ij,ijk->k", tip_grad, jac[:, :3])
                angular_grad = np.einsum("ijk,ik->ij", skew, axes)
                grad += np.einsum("ij,ijk->k", angular_grad, jac[:, 3:])
                grad[2:] += (pose_weight / delta) * pose
                grad += 2 * config.normal_delta * change
            return loss / delta + config.normal_delta * (change @ change)

        return objective

    def _filter_joint_motion(
        self, previous: HandEstimate, solution: np.ndarray, pinch: np.ndarray, dt: float
    ) -> np.ndarray:
        """静止时降低截止频率。指尖移动或对捏开度变化时，仅加快参与的手指。"""
        fk, config = self.fk, self.config
        start, last = previous.raw_qpos, previous.filtered_qpos
        cutoff = np.full(len(FINGER_STARTS), config.low_pass_cutoff_hz, dtype=float)
        boost_pinch = config.pinch_boost_hz > 0 and pinch.any()
        if config.motion_boost_hz or boost_pinch:
            before, after = fk.fingertips(last), fk.fingertips(solution)
            if config.motion_boost_hz:
                # 两帧指尖均值估计运动强度，减弱来回抖动对截止频率的影响。
                motion = np.linalg.norm((fk.fingertips(start) + after) / 2 - before, axis=1)
                cutoff += config.motion_boost_hz * smoothstep(motion / config.tip_response_m)
            if boost_pinch:
                gap = pinch * np.abs(tip_gaps(after) - tip_gaps(before))
                gaps = np.concatenate(([gap.max()], gap))
                cutoff += config.pinch_boost_hz * smoothstep(gaps / config.gap_response_m)
        # 两次有效采样间按线性变化积分一阶低通，不额外缓存或等待未来帧。
        k = 2 * pi * cutoff[JOINT_FINGER] * dt
        gain = -np.expm1(-k)
        return last + gain * (start - last) + (1 - gain / k) * (solution - start)
