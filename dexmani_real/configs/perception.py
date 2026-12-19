"""场景点云和手部、物体模板的实验参数。"""

from dataclasses import dataclass

import numpy as np

from dexmani_real.configs.validation import require_integers, require_nonnegative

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

    def validate(self) -> None:
        require_integers(self, "num_points", minimum=1)
        if self.min_component_points is not None:
            require_integers(self, "min_component_points", minimum=2)
        if type(self.remove_table) is not bool:
            raise TypeError("remove_table must be bool")
        if self.remove_table:
            require_nonnegative(self, "table_margin_m")
        self.workspace_bounds()

    def workspace_bounds(self, *, xy_only: bool = False) -> np.ndarray:
        """桌面标定只需要 XY，不能用场景云的 Z 边界裁掉桌面。"""
        workspace = np.asarray(self.workspace, dtype=np.float64)
        if workspace.shape != (6,):
            raise ValueError("workspace must contain xyz lower and upper bounds")
        bounds = workspace.reshape(2, 3)
        if xy_only:
            bounds = bounds[:, :2]
        if not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
            raise ValueError("workspace bounds must be finite and ordered")
        return bounds
