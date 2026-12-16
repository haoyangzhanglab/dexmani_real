"""场景点云和手部、物体模板的实验参数。"""

from dataclasses import dataclass

import numpy as np

from dexmani_real.configs.validation import require_integers

DEFAULT_HAND_NUM_POINTS = 1024
HOI_NUM_POINTS = 1024
HOI_MIN_POINTS_PER_OBJECT = 64
HOI_MAX_OBJECTS = HOI_NUM_POINTS // HOI_MIN_POINTS_PER_OBJECT


@dataclass(frozen=True)
class PointCloudConfig:
    remove_table: bool = True
    num_points: int = 1024
    table_margin_m: float = 0.010
    workspace: tuple[float, ...] = (0.15, -0.50, 0.0, 0.85, 0.50, 0.80)
    # None 仅做半径密度筛选，跳过连通图。
    min_component_points: int | None = 10

    def validate(self) -> np.ndarray:
        """启用点云时校验一次，返回工作空间的 XYZ 下界和上界。"""
        require_integers(self, "num_points", minimum=1)
        if self.min_component_points is not None:
            require_integers(self, "min_component_points", minimum=2)
        if type(self.remove_table) is not bool:
            raise TypeError("remove_table must be bool")
        if self.remove_table and (not np.isfinite(self.table_margin_m) or self.table_margin_m < 0):
            raise ValueError("table_margin_m must be finite and nonnegative")
        workspace = np.asarray(self.workspace, dtype=np.float64)
        if workspace.shape != (6,) or not np.isfinite(workspace).all() or np.any(workspace[:3] >= workspace[3:]):
            raise ValueError("workspace must contain finite ordered xyz lower/upper bounds")
        return workspace.reshape(2, 3)
