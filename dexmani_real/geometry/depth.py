import cv2
import numpy as np
from dexmani_real.configs.real import PointCloudFilter

NEIGHBORHOOD_KERNEL = np.ones((3, 3), dtype=np.uint8)

def filter_depth(depth_m: np.ndarray, config: PointCloudFilter) -> np.ndarray:
    """标定与点云共用的原生深度掩码 [H, W]。3×3 窗内，邻居数不含中心，深度极差含中心。"""
    near_m, far_m = config.depth_range_m
    valid = cv2.inRange(depth_m, np.asarray(near_m), np.asarray(far_m))

    # 求最小值时用量程上限填空洞，求最大值时用零，避免缺测造成假边缘。
    local_min_m: np.ndarray = cv2.erode(
        cv2.copyTo(depth_m, valid, np.full_like(depth_m, far_m)),
        NEIGHBORHOOD_KERNEL,
    )
    local_max_m: np.ndarray = cv2.dilate(cv2.copyTo(depth_m, valid), NEIGHBORHOOD_KERNEL)

    # inRange 用 255 标记有效像素。窗口和包含中心，图像外补零。
    mask_sum: np.ndarray = cv2.boxFilter(
        valid, cv2.CV_16U, (3, 3),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )

    supported = mask_sum >= 255 * (config.depth_min_support + 1)
    continuous = local_max_m - local_min_m <= config.edge_jump_m
    return (valid != 0) & supported & continuous
