"""运动约束、工作空间与环境碰撞配置。"""

from dataclasses import dataclass

import numpy as np

from dexmani_real.configs.validation import require_positive
from dexmani_real.paths import TABLE_PLANE_RELATIVE_PATH


@dataclass(frozen=True)
class MotionConfig:
    """末端跟随时的关节目标约束，默认值待真机验证。"""

    ik_target_speed_deg_s: float = 75.0
    # 加权末端雅可比的 σ_min / σ_max 低于此值时增大阻尼。
    ik_singularity_threshold: float = 0.06
    # 低频策略也要限制单拍跳变。
    ik_max_joint_step_deg: float = 5.0
    # VR 和点动给伺服制动留出的距离。策略贴边目标仍按原请求求解。
    ik_workspace_margin_m: float = 0.005
    # 相对本拍关节反馈的单轴目标偏差，包含反馈延迟与伺服插值滞后。
    ik_max_tracking_error_deg: float = 25.0
    # 单轴相邻目标速度差与有效限速之比。大于 1 可立即停下或反向，2 允许全速反向。
    ik_max_rate_change_ratio: float = 4 / 3

    def validate(self) -> None:
        require_positive(self, "ik_target_speed_deg_s", "ik_max_joint_step_deg", "ik_max_tracking_error_deg")
        if not 0 <= self.ik_workspace_margin_m < np.inf:
            raise ValueError("ik_workspace_margin_m must be finite and non-negative")
        if not 0 < self.ik_singularity_threshold < 1:
            raise ValueError("ik_singularity_threshold must be in (0, 1)")
        if not 1 < self.ik_max_rate_change_ratio <= 2:
            raise ValueError("ik_max_rate_change_ratio must be in (1, 2]")


@dataclass(frozen=True)
class WorkspaceBounds:
    """机器人基座系 XYZ 工作空间，单位 m。"""

    x_min: float = 0.25
    x_max: float = 0.72
    y_min: float = -0.50
    y_max: float = 0.50
    z_min: float = 0.05
    z_max: float = 0.50

    def as_array(self) -> np.ndarray:
        bounds = np.array(
            ((self.x_min, self.x_max), (self.y_min, self.y_max), (self.z_min, self.z_max)), dtype=np.float64
        )
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("workspace bounds must be finite and ordered")
        return bounds


@dataclass(frozen=True)
class StaticCollisionBox:
    """基座系轴对齐静态盒体；尺寸为沿 X/Y/Z 轴的完整边长，单位米。"""

    center_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size_xyz_m: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class EnvironmentConfig:
    workspace: WorkspaceBounds = WorkspaceBounds()
    # 末端策略请求和已有越界起点的最大容差。IK 不允许从名义工作区向外越界。
    eef_workspace_tolerance_m: float = 0.005
    # HOME 使用的已标定静态障碍物。
    static_boxes: tuple[StaticCollisionBox, ...] = ()

    # HOME 碰撞检查和点云去桌面共用的标定。
    table_plane_path: str | None = TABLE_PLANE_RELATIVE_PATH
