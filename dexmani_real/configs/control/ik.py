"""单拍运动约束与差分 IK 求解参数。"""

from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np

from dexmani_real.configs.validation import (
    require_integers,
    require_nonnegative,
    require_positive,
    require_positive_floats,
)
from dexmani_real.kinematics import robot_model


@dataclass(frozen=True)
class WorkspaceBounds:
    """机器人基座系 XYZ 工作空间，单位 m。"""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def as_array(self) -> np.ndarray:
        bounds = np.array(
            ((self.x_min, self.x_max), (self.y_min, self.y_max), (self.z_min, self.z_max)), dtype=np.float64
        )
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("workspace bounds must be finite and ordered")
        return bounds


@dataclass(frozen=True)
class MotionConfig:
    """末端跟随时的关节目标约束，默认值待真机验证。"""

    ik_target_speed_deg_s: float
    # 加权末端雅可比的 σ_min / σ_max 低于此值时增大阻尼。
    ik_singularity_threshold: float
    # 低频策略也要限制单拍跳变。
    ik_max_joint_step_deg: float
    # VR 和点动给伺服制动留出的距离。策略贴边目标仍按原请求求解。
    ik_workspace_margin_m: float
    # 相对本拍关节反馈的单轴目标偏差，包含反馈延迟与伺服插值滞后。
    ik_max_tracking_error_deg: float
    # 单轴相邻目标速度差与有效限速之比。大于 1 可立即停下或反向，2 允许全速反向。
    ik_max_rate_change_ratio: float

    def validate(self) -> None:
        require_positive(self, "ik_target_speed_deg_s", "ik_max_joint_step_deg", "ik_max_tracking_error_deg")
        require_nonnegative(self, "ik_workspace_margin_m")
        if not 0 < self.ik_singularity_threshold < 1:
            raise ValueError("ik_singularity_threshold must be in (0, 1)")
        if not 1 < self.ik_max_rate_change_ratio <= 2:
            raise ValueError("ik_max_rate_change_ratio must be in (1, 2]")


@dataclass(frozen=True)
class IKConfig:
    """Pink 任务代价、约束缓冲和步长选择。"""

    # 求解调用依赖 DAQP 的容差选项。记录后端身份，但不开放 YAML 切换。
    qp_solver: ClassVar[str] = "daqp"

    position_scale_m: float
    posture_cost: float
    wrist_posture_cost: float
    fine_motion_error: float
    shape_recovery_start: float
    shape_recovery_full: float
    shape_cost: float
    shape_radius_rad: float
    shape_clearance_rad: float
    rate_cost: float
    min_singular_damping_fraction: float
    lm_damping: float
    joint_margin_rad: float
    task_step_scale: float
    max_task_step: float
    retry_fraction: float
    goal_tolerance: float
    min_step_fraction: float
    min_relative_progress_per_rad: float
    joint_approach_s: float
    workspace_approach_s: float
    joint_normal_approach_s: float
    workspace_step_fraction: float
    workspace_tolerance_fraction: float
    edge_speed_rad_s: float
    edge_slowdown_m: float
    backtracking_steps: int
    backtracking_ratio: float

    def __post_init__(self):
        # 代价项可为零以关闭次任务。姿态阻尼也定义臂形坐标，不能为零。
        require_positive_floats(
            self,
            allow_zero=(
                "shape_recovery_start",
                "shape_cost",
                "rate_cost",
                "lm_damping",
                "joint_margin_rad",
                "min_relative_progress_per_rad",
                "min_singular_damping_fraction",
                "workspace_tolerance_fraction",
            ),
        )
        require_integers(self, "backtracking_steps", minimum=1)
        if self.backtracking_ratio >= 1:
            raise ValueError("ik.backtracking_ratio must be in (0, 1)")
        if self.shape_recovery_start >= self.shape_recovery_full:
            raise ValueError("shape_recovery_start must be below shape_recovery_full")
        if (
            max(
                self.retry_fraction,
                self.min_singular_damping_fraction,
                self.workspace_step_fraction,
                self.workspace_tolerance_fraction,
                self.min_step_fraction,
            )
            > 1
        ):
            raise ValueError("IK fractions must not exceed 1")

    def recording_parameters(self) -> dict:
        """记录求解器和模型身份，避免读取实验参数时必须初始化原生求解库。"""
        return {
            "name": "Pink",
            "qp_solver": self.qp_solver,
            "redundancy": "fixed_arm_wrist_coordinate",
            **asdict(self),
            "urdf": robot_model.XARM7_XHAND_RIGHT_URDF_PATH.name,
        }
