"""彩色针孔网格上的 RGB-D 与相机射线。"""

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class RGBDFrame:
    """RGB 和米制光轴深度共用针孔内参 K，序号与时间戳来自原始帧。"""

    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    source_sequence: int
    timestamp_ns: int


def camera_rays(shape, intrinsics, pixel_stride):
    """固定采样网格；Z=1 使射线参数等于相机深度。"""
    v, u = np.mgrid[0 : shape[0] : pixel_stride, 0 : shape[1] : pixel_stride]
    return np.stack(
        (
            (u - intrinsics[0, 2]) / intrinsics[0, 0],
            (v - intrinsics[1, 2]) / intrinsics[1, 1],
            np.ones_like(u),
        ),
        axis=-1,
    )
