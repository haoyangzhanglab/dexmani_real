import cv2
import numpy as np
from numba import njit
from dexmani_real.configs.real import PointCloudFilter

NEIGHBORHOOD_KERNEL = np.ones((3, 3), dtype=np.uint8)

def filter_depth(depth_m: np.ndarray, config: PointCloudFilter) -> np.ndarray:
    near_m, far_m = config.depth_range_m
    valid = np.logical_and(depth_m >= near_m, depth_m <= far_m, order="C")

    # 用远端填充局部最小值窗口，近端填充最大值窗口，避免无效深度制造假边缘。
    local_min = np.where(valid, depth_m, np.float32(far_m))
    local_max = np.where(valid, depth_m, np.float32(near_m))
    cv2.erode(local_min, NEIGHBORHOOD_KERNEL, dst=local_min)
    cv2.dilate(local_max, NEIGHBORHOOD_KERNEL, dst=local_max)

    # 跳变和支持度分别沿用局部极值和填入 NaN 后的深度精度，避免临界像素改变判定。
    jump_m = local_min.dtype.type(config.edge_jump_m)
    band_m = np.result_type(depth_m, np.nan).type(config.edge_surface_band_m)
    return _surface_support(
        depth_m, valid, local_min, local_max, jump_m, band_m,
        config.depth_min_support, config.edge_min_support,
    )

@njit(cache=True, nogil=True)
def _surface_support(depth, mask, local_min, local_max, jump_m, band_m, min_support, edge_min_support):
    # 先筛掉跳变处不贴近任一表面的点，边界外和被筛掉的点都不提供邻域支持。
    height, width = depth.shape
    padded = np.full((height + 2, width + 2), np.nan, type(band_m))
    surface_band = local_min.dtype.type(band_m)
    for y in range(height):
        for x in range(width):
            z = depth[y, x]
            low, high = local_min[y, x], local_max[y, x]
            edge = high - low > jump_m
            if mask[y, x] and (not edge or min(z - low, high - z) <= surface_band):
                padded[y + 1, x + 1] = z
            mask[y, x] = edge

    # 邻域只读 padded，范围掩码可依次复用为边缘标记和最终结果。
    for y in range(1, height + 1):
        for x in range(1, width + 1):
            center = padded[y, x]
            cardinal = diagonal = 0
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                cardinal += abs(center - padded[y + dy, x + dx]) <= band_m
            for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                diagonal += abs(center - padded[y + dy, x + dx]) <= band_m

            support = cardinal + diagonal
            if mask[y - 1, x - 1]:
                mask[y - 1, x - 1] = cardinal == 4 and support >= edge_min_support
            else:
                mask[y - 1, x - 1] = support >= min_support
    return mask
