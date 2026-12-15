"""结合 DexPilot 向量与指节方向目标的有界 XHand 重定向。"""

from collections.abc import Callable, Sequence
from math import expm1

import nlopt
import numpy as np

from dexmani_real.config.teleop import HandRetargetingConfig
from dexmani_real.config.xhand import HandConfig
from dexmani_real.geometry import robot_model
from dexmani_real.geometry.kinematics import HandFK
from dexmani_real.retargeting.filtering import LandmarkFilterState, filter_landmarks
from dexmani_real.retargeting.landmarks import (
    FINGER_CHAINS,
    HandAnchor,
    HandCalibration,
    HandGeometry,
    HandGeometryRejected,
    PalmLandmarks,
)

# 指尖依次为拇、食、中、无名、小指。前十行是两两差向量，后五行是手基座到指尖。
PAIR_I, PAIR_J = np.triu_indices(5, k=1)
_TIPS = np.eye(5)
TIP_VECTORS = np.vstack((_TIPS[PAIR_I] - _TIPS[PAIR_J], _TIPS))


def _smoothstep(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def thumb_competition(thumb_gaps: np.ndarray) -> np.ndarray:
    """拇指到食、中、无名、小指的距离。比无名指近 5 mm 才保留全部额外增益。"""
    return _smoothstep((thumb_gaps[..., 2:3] - thumb_gaps) / 0.005)


def _segment_directions(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    segments = (positions[:, 1:] - positions[:, :-1]).reshape(-1, 3)
    lengths = np.linalg.norm(segments, axis=1, keepdims=True)
    return segments / lengths, lengths


def _direction_loss(positions, jacobians, target_directions, direction_weight, gradient) -> float:
    directions, lengths = _segment_directions(positions)
    residual = directions - target_directions
    weight = direction_weight / len(residual)
    if jacobians is not None:
        segment_jacobians = (jacobians[:, 1:] - jacobians[:, :-1]).reshape(-1, 3, robot_model.HAND_DOF)
        # 将单位向量雅可比的切平面投影作用到残差上。
        tangent_residual = residual - directions * (residual * directions).sum(axis=1, keepdims=True)
        gradient += weight * np.einsum("si,sij->j", tangent_residual / lengths, segment_jacobians)
    return 0.5 * weight * (residual**2).sum()


def _pinch_targets(points, fingertips, config: HandRetargetingConfig):
    """将人手间距映射到机器人指尖向量，返回 10 个指间和 5 个掌到指尖的目标及权重。"""
    target_vectors = TIP_VECTORS @ fingertips
    human_vectors = TIP_VECTORS[:10] @ points[FINGER_CHAINS[:, -1]]
    gaps = np.linalg.norm(human_vectors, axis=1)
    full = config.pinch_full_m
    start = config.pinch_start_m
    gains = _smoothstep((start - gaps) / (start - full))
    thumb_gaps = gaps[:4]
    thumb_gains = gains[:4] * thumb_competition(thumb_gaps)
    pair_gains = np.minimum(gains[4:], np.minimum(thumb_gains[PAIR_I[4:] - 1], thumb_gains[PAIR_J[4:] - 1]))
    target_thumb_vectors = target_vectors[:4]
    projected_gaps = np.linalg.norm(target_thumb_vectors, axis=1)
    shrink = np.minimum(1.0, np.maximum(thumb_gaps, full) / np.maximum(projected_gaps, 1e-9))
    target_thumb_vectors *= (1.0 + thumb_gains * (shrink - 1.0))[:, None]
    target_vectors[4:10] += pair_gains[:, None] * (human_vectors[4:] - target_vectors[4:10])
    # 保持原 dex-retargeting 0.4.6 的目标精度和 15 行归一化，掌到指尖权重为 15。
    target_vectors = target_vectors.astype(np.float32)
    weights = np.concatenate((1 + 15 * thumb_gains, 1 + 5 * pair_gains, np.full(5, 15.0))) * (2 / 15)
    return target_vectors, weights


class HandRetargeter:
    def __init__(self, config: HandRetargetingConfig, hand_config: HandConfig):
        config.validate()
        self.config = config
        self._direction_weight = config.direction_scale_m**2 / config.huber_delta_m
        self.limits = np.column_stack((hand_config.qpos_min_rad, hand_config.qpos_max_rad))
        self.calibration: HandCalibration | None = None
        self.clear()
        self.fk = HandFK()
        self.geometry = HandGeometry(self.fk, self.limits)
        # 关闭方向项时每次优化只计算五个指尖的位姿与雅可比。
        self._frame_ids = self.geometry.frame_ids if self._direction_weight else self.fk.fingertip_frame_ids
        self.optimizer = nlopt.opt(nlopt.LD_SLSQP, robot_model.HAND_DOF)
        self.optimizer.set_maxeval(config.max_evaluations)
        self.optimizer.set_maxtime(config.max_solve_time_s)
        self.optimizer.set_ftol_abs(1e-7)

    def calibrate(self, samples: Sequence[PalmLandmarks]) -> None:
        """用同一连接内的有效掌系样本估计骨长和掌宽，失稳时保留原标定。"""
        if len(samples) < self.config.calibration_samples:
            raise ValueError(f"hand calibration requires {self.config.calibration_samples} frames")
        lengths = np.array([p.lengths[:, 1:] for p in samples])
        widths = np.array([p.palm_width for p in samples])
        bones, width = np.median(lengths, axis=0), np.median(widths)
        bone_mad = np.median(np.abs(lengths - bones), axis=0) / bones
        width_mad = np.median(np.abs(widths - width)) / width
        if max(bone_mad.max(), width_mad) > self.config.calibration_max_relative_mad:
            raise ValueError("hand calibration bone lengths are unstable")
        self.calibration = HandCalibration(bones, float(width))
        self.clear()

    def clear(self) -> None:
        """更换标定或放弃锚点时，同时丢弃关节参考和滤波历史。"""
        self.reference: tuple[np.ndarray, int] | None = None
        self._filter_state: LandmarkFilterState | None = None

    def reset(self, initial_qpos: np.ndarray, *, timestamp_ns: int) -> None:
        if timestamp_ns <= 0:
            raise ValueError("hand reset timestamp must be positive")
        qpos = robot_model.hand_reference_from_feedback(initial_qpos, *self.limits.T)
        self.reference = qpos, int(timestamp_ns)
        self._filter_state = None

    def propose_target(
        self,
        landmarks: np.ndarray,
        *,
        timestamp_ns: int,
        anchor: HandAnchor | None = None,
        filter_timestamp_ns: int,
        sequence_id: int,
    ) -> tuple[np.ndarray | None, str | None, LandmarkFilterState | None]:
        reference = self.reference
        if reference is None:
            raise RuntimeError("hand retargeting requires a reset pose")
        q_prev, reference_ns = reference
        if timestamp_ns < reference_ns:
            raise ValueError("hand computation time moved backwards")
        dt_s = (timestamp_ns - reference_ns) * 1e-9
        return self._solve(
            landmarks, q_prev, dt_s, anchor=anchor, filter_timestamp_ns=filter_timestamp_ns, sequence_id=sequence_id
        )

    def anchor_step(self, landmarks, previous, period_s, *, filter_timestamp_ns: int, sequence_id: int):
        """在保持期间细化人手估计；估计帧成功后提交滤波状态。"""
        q, _, state = self._solve(
            landmarks, previous, period_s, filter_timestamp_ns=filter_timestamp_ns, sequence_id=sequence_id
        )
        if state is not None:
            self._filter_state = state
        return q

    def _solve(self, landmarks, q_prev, dt_s, *, anchor=None, filter_timestamp_ns, sequence_id):
        calibration = self.calibration
        if calibration is None:
            raise RuntimeError("hand retargeting requires calibration")
        state = None
        if dt_s == 0:
            return q_prev.copy(), None, None
        tau = self.config.smoothing_tau_s
        alpha = 1.0 if tau == 0 else -expm1(-dt_s / tau)
        try:
            palm = PalmLandmarks(landmarks)
            raw_points = palm.points
            calibration.check_lengths(palm, self.config.bone_length_tolerance)
            if self.config.landmark_filter == "one_euro":
                state = filter_landmarks(
                    palm,
                    calibration,
                    self.config,
                    self._filter_state,
                    timestamp_ns=filter_timestamp_ns,
                    sequence_id=sequence_id,
                )
                palm = state.palm
            if anchor is not None and np.allclose(raw_points, anchor.palm_points, atol=1e-9, rtol=0):
                # 同一掌系手形复用已求得的绝对锚点，回程仍遵守平滑和速度界。
                step = self.config.max_joint_speed_rad_s * dt_s
                delta = np.clip(alpha * (anchor.human_qpos - q_prev), -step, step)
                return np.clip(q_prev + delta, *self.limits.T), None, state
            requested_q = robot_model.validate_hand_qpos(
                calibration.project_qpos(palm.directions[:, 1:], self.geometry)
            )
            solution = self._optimize(palm.points, requested_q, q_prev, dt_s, alpha)
            return solution, None, state
        except (nlopt.RoundoffLimited, HandGeometryRejected, robot_model.HandTargetRejected) as exc:
            return None, str(exc) or type(exc).__name__, None

    def _optimize(self, points, requested_q, q_prev, dt_s, alpha) -> np.ndarray:
        """用上次提交或误差更小的几何种子启动 SLSQP，返回速度受限的平滑解。"""
        if q_prev is None:
            q_prev = np.clip(requested_q, *self.limits.T)
        objective = self._objective(points, requested_q, q_prev, dt_s)
        # 在滤波前放宽速度界，使滤波后的目标仍可达到配置的最大关节速度。
        step = self.config.max_joint_speed_rad_s * dt_s / alpha
        lower = np.maximum(self.limits[:, 0], q_prev - step)
        upper = np.minimum(self.limits[:, 1], q_prev + step)
        initial_q = q_prev
        if self.config.use_geometry_seed:
            geometry_seed = np.clip(requested_q, lower, upper)
            no_gradient = np.empty(0)
            if not np.array_equal(q_prev, geometry_seed) and (
                objective(q_prev, no_gradient) > objective(geometry_seed, no_gradient)
            ):
                initial_q = geometry_seed
        self.optimizer.set_lower_bounds(lower)
        self.optimizer.set_upper_bounds(upper)
        self.optimizer.set_min_objective(objective)
        solution = self.optimizer.optimize(initial_q.copy())
        if not np.isfinite(self.optimizer.last_optimum_value()):
            raise ValueError("hand solver objective is non-finite")
        solution = robot_model.validate_hand_target(solution, lower, upper)
        if alpha != 1.0:
            solution = q_prev + alpha * (solution - q_prev)
        return solution

    def commit(self, qpos: np.ndarray, *, timestamp_ns: int, filter_state: LandmarkFilterState | None = None) -> None:
        # 控制线程在发送正常返回后更新最后提交参考；拒绝的目标不推进滤波状态。
        if self.reference is None or timestamp_ns < self.reference[1]:
            raise ValueError("committed hand time moved backwards or reset is missing")
        if filter_state is not None:
            self._filter_state = filter_state
        self.reference = qpos.copy(), int(timestamp_ns)

    def _objective(
        self, points: np.ndarray, requested_q: np.ndarray, q_prev: np.ndarray, dt_s: float
    ) -> Callable[[np.ndarray, np.ndarray], float]:
        # NLopt 持有回调。只捕获 FK 和目标数据，避免回调反向持有求解器。
        fk, frame_ids, direction_weight = self.fk, self._frame_ids, self._direction_weight
        positions, _ = fk.positions(requested_q, frame_ids)
        fingers = positions.reshape(5, -1, 3)
        target_directions = _segment_directions(fingers)[0] if direction_weight else None
        target_vectors, weights = _pinch_targets(points, fingers[:, -1], self.config)
        delta = self.config.huber_delta_m
        damping = self.config.damping_s / dt_s

        def objective(candidate: np.ndarray, gradient: np.ndarray) -> float:
            points, jacobians = fk.positions(candidate, frame_ids, with_jacobians=gradient.size > 0)
            fingers = points.reshape(5, -1, 3)
            residual = TIP_VECTORS @ fingers[:, -1] - target_vectors
            lengths = np.linalg.norm(residual, axis=1)
            # 对向量范数使用 Smooth L1。导数在零残差时自然为零。
            quadratic = np.minimum(lengths, delta)
            value = np.dot(weights, quadratic * (lengths - 0.5 * quadratic)) / delta
            difference = candidate - q_prev
            value += 0.5 * damping * np.dot(difference, difference)
            if jacobians is not None:
                jacobians = jacobians.reshape(5, -1, 3, robot_model.HAND_DOF)
                tip_grad = TIP_VECTORS.T @ (residual * (weights / np.maximum(lengths, delta))[:, None])
                gradient[:] = np.einsum("ij,ijk->k", tip_grad, jacobians[:, -1]) + damping * difference
            if target_directions is not None:
                value += _direction_loss(fingers, jacobians, target_directions, direction_weight, gradient)
            return value

        return objective
