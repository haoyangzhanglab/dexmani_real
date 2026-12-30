import cv2
import numpy as np
from dexmani_real.configs.real import PointCloudFilter

NEIGHBORHOOD_KERNEL = np.ones((3, 3), dtype=np.uint8)

def filter_depth(depth_m: np.ndarray, config: PointCloudFilter) -> np.ndarray:
    """保留 3×3 邻域内有足够有效邻点且无深度跳变的原始像素。"""
    near_m, far_m = config.depth_range_m
    valid = cv2.inRange(depth_m, np.asarray(near_m), np.asarray(far_m))

    # 空洞分别填远端和零，不影响有效邻域的极值。
    local_min_m: np.ndarray = cv2.erode(
        cv2.copyTo(depth_m, valid, np.full_like(depth_m, far_m)), NEIGHBORHOOD_KERNEL,
    )
    local_max_m: np.ndarray = cv2.dilate(cv2.copyTo(depth_m, valid), NEIGHBORHOOD_KERNEL)

    # inRange 每个有效像素为 255。邻域和包含中心，阈值也相应多计一个像素。
    mask_sum: np.ndarray = cv2.boxFilter(
        valid, cv2.CV_16U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT,
    )
    return (
        (valid != 0)
        & (local_max_m - local_min_m <= config.edge_jump_m)
        & (mask_sum >= 255 * (config.depth_min_support + 1))
    )
