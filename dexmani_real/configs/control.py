"""运动约束、工作空间与环境碰撞配置。"""

from dataclasses import dataclass

import numpy as np

from dexmani_real.paths import TABLE_PLANE_RELATIVE_PATH


@dataclass(frozen=True)
class MotionConfig:
    """共享 EEF 目标变化约束；默认值待真机验证。"""

    ik_target_speed_deg_s: float = 75.0
    ik_singularity_threshold: float = 0.06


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
    # 最终 EEF 验收允许超出名义工作空间的距离，向外放宽边界。
    eef_workspace_tolerance_m: float = 0.005
    # HOME 使用的已标定静态障碍物。
    static_boxes: tuple[StaticCollisionBox, ...] = ()

    # HOME 碰撞检查和点云去桌面共用的标定。
    table_plane_path: str | None = TABLE_PLANE_RELATIVE_PATH
