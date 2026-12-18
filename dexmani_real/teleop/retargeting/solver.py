"""XHand 向量与手形联合重定向。求解、滤波和已确认的设备目标分开保存。"""

from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from math import isfinite, pi

import nlopt
import numpy as np
import pinocchio as pin

from dexmani_real.configs.teleop import HandRetargetingConfig
from dexmani_real.configs.xhand import HandConfig
from dexmani_real.control.collision import FingerCollisions
from dexmani_real.geometry import robot_model
from dexmani_real.geometry.kinematics import HandFK
from dexmani_real.geometry.robot_model import HandTargetRejected
from dexmani_real.teleop.retargeting import landmarks as geometry

TIP_RESPONSE_M = 0.0035
GAP_RESPONSE_M = 0.003
FINGER_STARTS = np.array([finger.start for finger in robot_model.XHAND_FINGERS])
JOINT_FINGER = np.repeat(np.arange(len(FINGER_STARTS)), robot_model.XHAND_FINGER_DOFS)
# 同一线性映射的前五行取腕尖向量，后四行取长指尖到拇指尖的差。转置将梯度汇回五指。
_TIPS = np.eye(len(FINGER_STARTS))
VECTOR_MAP = np.vstack((_TIPS, _TIPS[0] - _TIPS[1:]))


@dataclass(frozen=True, slots=True)
class HandEstimate:
    """SDK 顺序的求解与滤波状态。候选保留原始解和跨指保护影响的关节，设备目标另存。"""

    raw_qpos: np.ndarray
    filtered_qpos: np.ndarray
    source_ns: int
    blocked: np.ndarray | None = None


class HandRetargeter:
    def __init__(self, config: HandRetargetingConfig, hand_config: HandConfig):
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
        self.fk = HandFK()
        self.fingers = FingerCollisions(self.fk)
        self.geometry = geometry.XHandGeometry(self.fk, self.limits, pinch_enabled=config.pinch_weight > 0)
        self.direction_weight = config.direction_weight * self.fk.distal_lengths[:, None] ** 2
        self.opt = nlopt.opt(nlopt.LD_SLSQP, robot_model.HAND_DOF)
        self.opt.set_ftol_abs(1e-8)
        self.opt.set_maxeval(config.max_evaluations)
        self.opt.set_maxtime(config.max_solve_time_s)
        self.clear()

    def recording_parameters(self) -> dict:
        path = robot_model.XHAND_RIGHT_URDF_PATH
        return {
            "name": "XHand fingertip vectors + distal directions + posture + opposition",
            "urdf": path.name,
            "urdf_sha256": sha256(path.read_bytes()).hexdigest(),
            **asdict(geometry.PARAMS),
            "opposition_axis": geometry.OPPOSITION.tolist(),
            "finger_step_subdivisions": self.fingers.SUBDIVISIONS,
            "tip_response_m": TIP_RESPONSE_M,
            "gap_response_m": GAP_RESPONSE_M,
            "ftol_abs": self.opt.get_ftol_abs(),
            "hpp_fcl_version": version("hpp-fcl"),
            "nlopt_version": nlopt.__version__,
            "pinocchio_version": pin.__version__,
        }

    def clear(self) -> None:
        self.reference: tuple[np.ndarray, int] | None = None
        self.previous: HandEstimate | None = None
        self.relative: geometry.RelativeAnchor | None = None

    def reset(self, initial_qpos: np.ndarray, *, timestamp_ns: int, anchor: geometry.HandShape | None = None) -> None:
        """普通示教跟随绝对手形。接管时用本帧手形和实测抓握建立相对零点。"""
        self.clear()
        qpos = robot_model.hand_reference_from_feedback(initial_qpos, *self.limits.T)
        if self.fingers.intersects(qpos):
            raise HandTargetRejected("XHand fingers intersect at start")
        if anchor is not None:
            self.relative = geometry.RelativeAnchor(self.geometry, anchor, qpos)
        self.reference = qpos, timestamp_ns

    def _solve(self, shape: geometry.HandTargets, seed: np.ndarray) -> np.ndarray:
        """匹配指尖位置、对指向量和末节方向，同时约束关节姿态与帧间变化。"""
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

        try:
            self.opt.set_min_objective(objective)
            solution = self.opt.optimize(seed)
        except (nlopt.RoundoffLimited, nlopt.ForcedStop, RuntimeError) as exc:
            raise HandTargetRejected(f"XHand SLSQP failed: {exc}") from exc
        status = self.opt.last_optimize_result()
        if not nlopt.SUCCESS <= status <= nlopt.XTOL_REACHED or not isfinite(self.opt.last_optimum_value()):
            raise HandTargetRejected(f"XHand SLSQP did not converge (status {status})")
        return robot_model.validate_hand_target(solution, *self.limits.T)

    def _filter(self, previous: HandEstimate, solution: np.ndarray, pinch: np.ndarray, dt: float) -> np.ndarray:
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
                cutoff += config.motion_boost_hz * geometry.smoothstep(motion / TIP_RESPONSE_M)
            if boost_pinch:
                gap = pinch * np.abs(geometry.tip_gaps(after) - geometry.tip_gaps(before))
                gaps = np.concatenate(([gap.max()], gap))
                cutoff += config.pinch_boost_hz * geometry.smoothstep(gaps / GAP_RESPONSE_M)
        # 两次有效采样间按线性变化积分一阶低通，不额外缓存或等待未来帧。
        k = 2 * pi * cutoff[JOINT_FINGER] * dt
        gain = -np.expm1(-k)
        return last + gain * (start - last) + (1 - gain / k) * (solution - start)

    def propose_target(
        self, hand: geometry.HandShape, *, source_ns: int, timestamp_ns: int, period_s: float
    ) -> tuple[np.ndarray, HandEstimate]:
        """从已校验的人手观测求解。候选解只有在联合提交成功后才进入滤波历史。"""
        if self.reference is None:
            raise RuntimeError("hand retargeting requires a reset pose")
        q_prev, reference_ns = self.reference
        if timestamp_ns < reference_ns:
            raise ValueError("hand computation time moved backwards")
        previous = self.previous
        if previous is not None and source_ns <= previous.source_ns:
            raise ValueError("landmark sample time must advance")
        if self.relative is not None and previous is None:
            # 接管首帧直接保持已检查过限位和跨指相交的实测抓握。
            return q_prev, HandEstimate(q_prev, q_prev, source_ns)

        # 接管时允许保持余量区内的抓握。每次只按已提交位置放宽，退回后不能再次越过。
        lower = np.minimum(q_prev, self.inner_lower)
        upper = np.maximum(q_prev, self.inner_upper)
        self.opt.set_lower_bounds(lower)
        self.opt.set_upper_bounds(upper)
        seed = q_prev if previous is None else np.clip(previous.raw_qpos, lower, upper)
        shape = self.geometry.targets(hand, self.relative)
        solution = self._solve(shape, seed)
        filtered = solution
        if previous is not None:
            dt = (source_ns - previous.source_ns) * 1e-9
            filtered = self._filter(previous, solution, shape.pinch, dt)

        # 每指按最大关节增量等比限速。tanh 在速度边界前平滑减速，丢帧不积攒预算。
        step = self.max_joint_speed_rad_s * min(period_s, (timestamp_ns - reference_ns) * 1e-9)
        change = filtered - q_prev
        peak = np.maximum.reduceat(np.abs(change), FINGER_STARTS)
        gain = np.zeros_like(peak)
        if step > 0:
            np.divide(step * np.tanh(peak / step), peak, out=gain, where=peak > 0)
        requested = np.clip(q_prev + gain[JOINT_FINGER] * change, lower, upper)
        index_upper = min(upper[3], q_prev[3] + step)
        target, blocked = self.fingers.limit_step(q_prev, requested, index_upper)
        return target, HandEstimate(solution, filtered, source_ns, blocked)

    def commit(self, qpos: np.ndarray, *, timestamp_ns: int, estimate: HandEstimate | None) -> None:
        if self.reference is None or timestamp_ns < self.reference[1]:
            raise ValueError("committed hand time moved backwards or reset is missing")
        # 拒解后重发只推进设备参考，沿用上次完整提交的优化和滤波状态。
        self.reference = qpos, timestamp_ns
        if estimate is None:
            return
        # 跨指保护挡住的手指不能继续积累闭合量。提交成功后从已提交角度重新跟随，松手时即可反向。
        if estimate.blocked is not None:
            estimate = HandEstimate(
                np.where(estimate.blocked, qpos, estimate.raw_qpos),
                np.where(estimate.blocked, qpos, estimate.filtered_qpos),
                estimate.source_ns,
            )
        self.previous = estimate
