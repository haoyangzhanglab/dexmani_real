"""xArm7 单拍微分 IK 的可行范围。所有位置和速度均相对上次已提交目标。"""

from __future__ import annotations

from math import expm1, isfinite
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig
    from dexmani_real.kinematics.differential_ik import IKStep


class IKLimits:
    """操作限位、模型限位和伺服预算在此相交，求解器只在交集内提议目标。"""

    def __init__(self, config: RealConfig, model):
        arm, motion, environment = config.arm, config.motion, config.environment
        motion.validate()
        self.ik = config.ik
        self.max_step = np.deg2rad(motion.ik_max_joint_step_deg)
        self.max_tracking_error = np.deg2rad(motion.ik_max_tracking_error_deg)
        self.joints = np.column_stack((arm.joint_limit_lower, arm.joint_limit_upper))
        # 给伺服插值留余量。已在边缘的关节仍可保持或向内运动。
        margin = np.minimum(self.ik.joint_margin_rad, 0.25 * (self.joints[:, 1] - self.joints[:, 0]))
        self.approach_joints = self.joints + np.column_stack((margin, -margin))
        self.workspace = environment.workspace.as_array()
        tolerance = environment.eef_workspace_tolerance_m
        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("eef_workspace_tolerance_m must be finite and non-negative")
        margin = np.array([-tolerance, tolerance])
        self.workspace_with_tolerance = self.workspace + margin
        self.approach_workspace = self.workspace + self.ik.workspace_tolerance_fraction * margin
        inset = motion.ik_workspace_margin_m
        self.inner_workspace = self.workspace + np.array([inset, -inset])
        if (self.inner_workspace[:, 0] >= self.inner_workspace[:, 1]).any():
            raise ValueError("ik_workspace_margin_m leaves no interior workspace")
        lower, upper = model.lowerPositionLimit, model.upperPositionLimit
        if not np.isfinite((lower, upper)).all() or (lower >= upper).any():
            raise ValueError("arm model requires finite ordered joint limits")
        if ((self.joints[:, 0] < lower - 1e-5) | (self.joints[:, 1] > upper + 1e-5)).any():
            raise ValueError("operational limits exceed model limits")
        self.speed = min(
            np.deg2rad(motion.ik_target_speed_deg_s), arm.max_joint_velocity_rad_per_s, float(model.velocityLimit.min())
        )
        self.max_rate_change = motion.ik_max_rate_change_ratio * self.speed

    def joint_bounds(self, step: IKStep, xyz: np.ndarray, jacobian: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """两次线性化共用同一组绝对关节边界，不能在第二次求解时重置预算。"""
        q, dt = step.command, step.dt_s
        lo, hi = self.workspace.T
        left, right = np.maximum(xyz - lo, 0), np.maximum(hi - xyz, 0)
        # 靠近任一面时整体减速，限制短力臂处的转角和线性化误差。
        distance = min(left.min(), right.min())
        ramp = min(1.0, distance / self.ik.edge_slowdown_m)
        speed = self.speed - (1 - ramp) * max(0.0, self.speed - self.ik.edge_speed_rad_s)
        delta = min(self.max_step, speed * dt)

        # Ruckig 各轴独立制动。限制单个关节朝各面的位移贡献，不能依赖其他轴同步抵消。
        linear = jacobian[:3]
        lever = np.abs(linear)
        # 按剩余行程指数减速。一拍最多前进一个时间常数，低频时仍保留制动余量。
        fraction = -expm1(-min(1.0, dt / self.ik.joint_normal_approach_s))

        def travel(sign: int) -> np.ndarray:
            room = np.where(sign * linear > 0, right[:, None], left[:, None])
            angles = np.divide(room, lever, out=np.full_like(lever, np.inf), where=lever != 0)
            available = angles.min(axis=0)
            # 同向尚未跟上的位移也占用制动空间，反向退回不扣减。
            available -= np.maximum(0, sign * step.tracking_error)
            return np.clip(fraction * available, 0, delta)

        lo, hi = _approach_bounds(q, self.approach_joints, dt, self.ik.joint_approach_s)
        # 参考和内缩边界均在操作限位内，所有约束都允许原地保持。
        lower = np.maximum(q - travel(-1), lo)
        upper = np.minimum(q + travel(1), hi)
        if step.previous is not None:
            # 两次 QP 都约束相对上一提交的净位移。缩步和延迟发布只会把速度拉向零。
            lower = np.maximum(lower, q + dt * (step.previous.target_rate - self.max_rate_change))
            upper = np.minimum(upper, q + dt * (step.previous.target_rate + self.max_rate_change))
        return lower, upper, delta

    def workspace_bounds(
        self, start: np.ndarray, target: np.ndarray, dt_s: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """前两项约束真实 FK，后两项供基座系雅可比构造线性约束。"""
        # FK 按名义边界验收，已越界的轴只能保持或退回。线性化留出余量，但不挡住贴边目标。
        lo, hi = _approach_bounds(start, self.approach_workspace, dt_s, self.ik.workspace_approach_s)
        xyz_min = np.maximum(lo, np.minimum(start, self.workspace[:, 0]))
        xyz_max = np.minimum(hi, np.maximum(start, self.workspace[:, 1]))
        goal_min = np.maximum(xyz_min, np.minimum(target, self.inner_workspace[:, 0]))
        goal_max = np.minimum(xyz_max, np.maximum(target, self.inner_workspace[:, 1]))
        return xyz_min, xyz_max, goal_min, goal_max


def tracking_scale(delta: np.ndarray, error: np.ndarray, limit: float) -> float:
    """按各轴运动方向计算剩余跟踪额度，七轴共用一个比例。"""
    room = np.maximum(0, limit - np.sign(delta) * error)
    travel = np.abs(delta)
    outside = travel > room
    if not outside.any():
        return 1.0
    return float(np.min(room[outside] / travel[outside]))


def _approach_bounds(
    position: np.ndarray, limits: np.ndarray, dt_s: float, approach_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """接近边界时按剩余距离减速。已在缓冲区内时允许保持或退回。"""
    fraction = dt_s / (dt_s + approach_s)
    lo, hi = limits.T
    return position + fraction * np.minimum(lo - position, 0), position + fraction * np.maximum(hi - position, 0)
