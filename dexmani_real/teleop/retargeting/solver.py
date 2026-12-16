"""DexRoam 向量重定向。手形估计、相对接管和已确认的设备目标分开保存。"""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from math import isfinite

import nlopt
import numpy as np
import pinocchio as pin
import torch
from dex_retargeting.optimizer import VectorOptimizer
from dex_retargeting.robot_wrapper import RobotWrapper

from dexmani_real.configs.teleop import DEXROAM_SCALE, HandRetargetingConfig
from dexmani_real.configs.xhand import HandConfig
from dexmani_real.control.collision import FingerCollisions
from dexmani_real.geometry import robot_model
from dexmani_real.geometry.kinematics import HandFK
from dexmani_real.geometry.robot_model import HandTargetRejected
from dexmani_real.teleop.retargeting import landmarks as geometry

DEXROAM_COMMIT = "e539387a847ac3f70285bfd9ceb35cfff98db614"
# 上游将优化解转成 float32。XHand 所有关节 |q| < 2 rad。
SOLUTION_ROUNDOFF_RAD = np.finfo(np.float32).eps


@dataclass(frozen=True, slots=True)
class HandEstimate:
    """SDK 顺序的热启动解、低通历史和修正限位舍入后的候选目标。"""

    sequence_id: int
    raw_qpos: np.ndarray
    filtered_qpos: np.ndarray
    qpos: np.ndarray


@dataclass(frozen=True, slots=True)
class RelativeAnchor:
    """接管时的掌系向量、VECTOR 参考和实测关节角。"""

    vectors: np.ndarray
    reference: np.ndarray
    qpos: np.ndarray


class HandRetargeter:
    def __init__(self, config: HandRetargetingConfig, hand_config: HandConfig):
        config.validate()
        self.config = config
        self.limits = np.column_stack((hand_config.qpos_min_rad, hand_config.qpos_max_rad))
        robot_model.validate_joint_limits("XHand retargeting limits", self.limits.T, robot_model.XHAND_RATED_LIMITS)
        robot = RobotWrapper(str(robot_model.XHAND_RIGHT_URDF_PATH))
        self.fk = HandFK(robot.model)
        self.fingers = FingerCollisions(self.fk)
        joints = [robot.model.getFrameId(name) for name in robot_model.XHAND_SDK_JOINT_NAMES]
        zero = self.fk.forward(robot.q0, [*joints, *self.fk.fingertip_frame_ids])[:, :3, 3]
        self.geometry = geometry.XHandGeometry(zero[: len(joints)], zero[len(joints) :], self.limits)
        tips = geometry.TIP_INDICES
        self.vector = VectorOptimizer(
            robot,
            target_joint_names=robot.dof_joint_names,
            target_origin_link_names=["right_hand_link"] * len(tips),
            target_task_link_names=list(robot_model.XHAND_FINGERTIP_LINK_NAMES),
            target_link_human_indices=np.stack((np.zeros_like(tips), tips)),
            huber_delta=config.huber_delta_m,
            norm_delta=config.normal_delta,
            scaling=config.scaling_factor,
        )
        self.vector.set_joint_limit(self.limits[self.fk.sdk_to_urdf], epsilon=0)
        # NLopt 持有引用 VECTOR 的回调。用独立实例执行求解，避免 VECTOR 经自身 opt 形成循环引用。
        self.opt = nlopt.opt(self.vector.opt)
        self.opt.set_maxeval(config.max_evaluations)
        self.opt.set_maxtime(config.max_solve_time_s)
        self.midpoint = self.limits.mean(axis=1).astype(np.float32)
        self.relative: RelativeAnchor | None = None
        self.clear()

    def recording_parameters(self) -> dict:
        path = robot_model.XHAND_RIGHT_URDF_PATH
        return {
            "name": "DexRoam XHand VECTOR",
            "dexroam_commit": DEXROAM_COMMIT,
            "dex_retargeting_version": version("dex-retargeting"),
            "urdf": path.name,
            "urdf_sha256": sha256(path.read_bytes()).hexdigest(),
            "tip_indices": geometry.TIP_INDICES.tolist(),
            "input_scale": DEXROAM_SCALE,
            "pinch_flexion_rad": float(geometry.PINCH_FLEXION_RAD),
            "pinch_reach_m": self.geometry.pinch_reach.tolist(),
            "pinch_full_m": geometry.PINCH_FULL_M,
            "pinch_release_m": geometry.PINCH_RELEASE_M,
            "pinch_min_m": geometry.PINCH_MIN_M,
            "pinch_softness_m": geometry.PINCH_SOFTNESS_M,
            "opposition_axis": geometry.OPPOSITION.tolist(),
            "ftol_abs": self.opt.get_ftol_abs(),
            "relative_normal_delta": 0.0,
            "hpp_fcl_version": version("hpp-fcl"),
            "nlopt_version": nlopt.__version__,
            "pinocchio_version": pin.__version__,
            "torch_version": str(torch.__version__),
        }

    def clear(self) -> None:
        self.reference: tuple[np.ndarray, int] | None = None
        self.previous: HandEstimate | None = None
        if self.relative is not None:
            self.relative = None
            self.opt.set_lower_bounds(self.limits[self.fk.sdk_to_urdf, 0])
            self.vector.norm_delta = self.config.normal_delta

    def reset(
        self, initial_qpos: np.ndarray, *, timestamp_ns: int, anchor: tuple[int, np.ndarray] | None = None
    ) -> None:
        """普通示教跟随绝对手形。相对接管传入当前关键点包序号及其映射向量。"""
        if timestamp_ns <= 0:
            raise ValueError("hand reset timestamp must be positive")
        self.clear()
        qpos = robot_model.hand_reference_from_feedback(initial_qpos, *self.limits.T)
        if anchor is not None:
            if self.fingers.intersects(qpos):
                raise HandTargetRejected("XHand fingers intersect at takeover")
            sequence_id, vectors = anchor
            # 食指外展最多收回至中立位。已内收时允许原位接管和向外退回。
            lower = self.limits[:, 0].copy()
            lower[3] = max(lower[3], min(qpos[3], 0.0))
            self.opt.set_lower_bounds(lower[self.fk.sdk_to_urdf])
            self.vector.norm_delta = 0.0
            # VECTOR 内部乘 scaling_factor。抵消它对实测起点的缩放，只缩放后续位移。
            reference = self.fk.fingertips(qpos) / self.config.scaling_factor
            self.relative = RelativeAnchor(vectors, reference, qpos)
            self.previous = HandEstimate(sequence_id, qpos, qpos, qpos)
        self.reference = qpos, int(timestamp_ns)

    def target_vectors(self, landmarks: np.ndarray) -> np.ndarray:
        return self.geometry.vectors(landmarks)

    def _solve(self, ref: np.ndarray, seed: np.ndarray) -> np.ndarray:
        """按 DexRoam 的 Pinocchio 顺序求解。高层 retarget 会在 RuntimeError 时返回上一解。"""
        seed = seed[self.fk.sdk_to_urdf]
        try:
            objective = self.vector.get_objective_function(ref.astype(np.float32), np.empty(0), seed.astype(np.float32))
            self.opt.set_min_objective(objective)
            solution = self.opt.optimize(seed)
        except (nlopt.RoundoffLimited, nlopt.ForcedStop, RuntimeError) as exc:
            raise HandTargetRejected(f"XHand SLSQP failed: {exc}") from exc
        status = self.opt.last_optimize_result()
        if not nlopt.SUCCESS <= status <= nlopt.XTOL_REACHED or not isfinite(self.opt.last_optimum_value()):
            raise HandTargetRejected(f"XHand SLSQP did not converge (status {status})")
        return np.asarray(solution, dtype=np.float32)[self.fk.sdk_indices]

    def estimate(self, landmarks: np.ndarray, sequence_id: int) -> HandEstimate:
        """计算候选手形。腕包单独更新时不重复滤波，未提交的估计不推进历史。"""
        previous = self.previous
        if previous is not None:
            if sequence_id < previous.sequence_id:
                raise HandTargetRejected("hand landmark sequence moved backwards")
            if sequence_id == previous.sequence_id:
                return previous
        vectors = self.target_vectors(landmarks)
        anchor = self.relative
        if anchor is None:
            ref = vectors / DEXROAM_SCALE
            seed = self.midpoint if previous is None else previous.raw_qpos
            seed = np.clip(seed, *self.limits.T)
        else:
            ref = anchor.reference + (vectors - anchor.vectors) / DEXROAM_SCALE
            seed = anchor.qpos
        solution = self._solve(ref, seed)
        # 沿用 DexRoam 的 EMA。限位舍入和设备限速都不写回滤波历史。
        filtered = solution.astype(np.float64)
        if previous is not None:
            last = previous.filtered_qpos
            filtered = last + self.config.low_pass_alpha * (filtered - last)
        lo, hi = self.limits.T
        robot_model.validate_hand_target(filtered, lo - SOLUTION_ROUNDOFF_RAD, hi + SOLUTION_ROUNDOFF_RAD)
        return HandEstimate(sequence_id, solution, filtered, np.clip(filtered, lo, hi))

    def propose_target(
        self, landmarks: np.ndarray, sequence_id: int, *, timestamp_ns: int, period_s: float
    ) -> tuple[np.ndarray, HandEstimate]:
        if self.reference is None:
            raise RuntimeError("hand retargeting requires a reset pose")
        q_prev, reference_ns = self.reference
        if timestamp_ns < reference_ns:
            raise ValueError("hand computation time moved backwards")
        estimate = self.estimate(landmarks, sequence_id)
        # 首拍从实测或保持目标起算，后续以 SDK 确认的目标为准。丢帧不积攒速度预算。
        step = self.config.max_joint_speed_rad_s * min(period_s, (timestamp_ns - reference_ns) * 1e-9)
        target = np.clip(estimate.qpos, q_prev - step, q_prev + step)
        if self.relative is not None:
            target = self.fingers.limit_step(q_prev, target, min(self.limits[3, 1], q_prev[3] + step))
        return target, estimate

    def commit(self, qpos: np.ndarray, *, timestamp_ns: int, estimate: HandEstimate | None) -> None:
        if self.reference is None or timestamp_ns < self.reference[1]:
            raise ValueError("committed hand time moved backwards or reset is missing")
        # 拒解后重发只推进设备参考，沿用上次完整提交的优化和滤波状态。
        self.reference = qpos.copy(), int(timestamp_ns)
        if estimate is not None:
            self.previous = estimate
