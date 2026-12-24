"""场景点云和手部、物体模板的实验参数。"""

from dataclasses import dataclass

import numpy as np

from dexmani_real.configs.io import DEFAULTS
from dexmani_real.configs.validation import require_integers, require_nonnegative, require_positive_floats

# 场景云始终存储基座系 XYZ 和归一化 RGB，模型可只读取前三列。
XYZRGB_DIM = 6

# 物体点云直接写入定长的共享内存和 Raw 记录，修改布局需要同步迁移格式。
HOI_NUM_POINTS = 1024
HOI_POINT_SHAPE = (HOI_NUM_POINTS, 3)
HOI_MIN_POINTS_PER_OBJECT = 64
HOI_MAX_OBJECTS = HOI_NUM_POINTS // HOI_MIN_POINTS_PER_OBJECT


@dataclass(frozen=True)
class TemplateSamplingConfig:
    """冻结手部和物体表面的候选点分布，便于复现实验中的模板点序。"""

    seed: int
    candidates_per_point: int
    hand_min_area_m2: float

    def __post_init__(self) -> None:
        require_integers(self, "seed", minimum=0)
        # FPS 需要从多于目标点数的候选集中选取。
        require_integers(self, "candidates_per_point", minimum=2)
        require_nonnegative(self, "hand_min_area_m2")


DEFAULT_TEMPLATE_SAMPLING = TemplateSamplingConfig(**DEFAULTS["template_sampling"])


@dataclass(frozen=True)
class PointCloudFilter:
    """标定和训练使用相同的原生深度邻域判定。"""

    depth_range_m: tuple[float, float]
    edge_jump_m: float
    edge_surface_band_m: float
    depth_min_support: int
    edge_min_support: int
    voxel_size_m: float
    outlier_radius_m: float
    outlier_min_neighbors: int

    def __post_init__(self):
        object.__setattr__(self, "depth_range_m", tuple(self.depth_range_m))
        near, far = self.depth_range_m
        if not 0 < near < far < np.inf:
            raise ValueError("filter.depth_range_m must give two ordered, positive depths")
        require_positive_floats(self)
        require_integers(self, "depth_min_support", "edge_min_support", "outlier_min_neighbors", minimum=1)
        if max(self.depth_min_support, self.edge_min_support) > 8:
            raise ValueError("3x3 depth filtering supports at most eight neighbors")


@dataclass(frozen=True)
class PointCloudConfig:
    remove_table: bool
    num_points: int
    table_margin_m: float
    workspace: tuple[float, ...]
    # None 仅做半径密度筛选，跳过连通图。
    min_component_points: int | None
    filter: PointCloudFilter

    def __post_init__(self):
        object.__setattr__(self, "workspace", tuple(self.workspace))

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


_POINTCLOUD = DEFAULTS["pointcloud"]
DEFAULT_POINTCLOUD = PointCloudConfig(**(_POINTCLOUD | {"filter": PointCloudFilter(**_POINTCLOUD["filter"])}))
