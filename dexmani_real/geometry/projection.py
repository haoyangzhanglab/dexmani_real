"""从原生深度网格投影到去畸变的彩色图，整数像素坐标表示中心。

Z_d 和 Z_c 分别沿深度相机和彩色相机的光轴测量，单位为米。
反投影用 Z_d 保留原生几何，遮挡判断和对齐深度图共用 Z_c。
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import cv2
import numpy as np
from numba import njit
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot

RAY_BLOCK_ROWS = 32

@dataclass(frozen=True, slots=True)
class ColorRectification:
    maps: tuple[np.ndarray, np.ndarray] | None
    outside: np.ndarray | None

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        if self.maps is None:
            return rgb
        return cv2.remap(rgb, *self.maps, interpolation=cv2.INTER_LINEAR)

@lru_cache(maxsize=1)
def color_rectification(intrinsics: CameraIntrinsics) -> ColorRectification:
    """校正前后沿用同一内参，使 RGB 和投影深度共用彩色像素网格。"""
    coeffs = intrinsics.opencv_distortion()
    if coeffs is None:
        return ColorRectification(None, None)

    K = intrinsics.matrix()
    width, height = intrinsics.width, intrinsics.height
    float_maps: tuple[np.ndarray, np.ndarray] = cv2.initUndistortRectifyMap(
        K, coeffs, np.eye(3), K, (width, height), cv2.CV_32FC1,
    )

    # 定点化会舍入边界坐标，先在原图的浮点坐标上判断视野。
    u, v = float_maps
    outside = (u < 0) | (u > width - 1) | (v < 0) | (v > height - 1)
    maps = cv2.convertMaps(u, v, cv2.CV_16SC2)
    for grid in (*maps, outside):
        grid.setflags(write=False)
    return ColorRectification(maps, outside)

@lru_cache(maxsize=2)
def depth_rays(intrinsics: CameraIntrinsics) -> np.ndarray:
    """返回 [H, W, 3] 射线 r_d = [x, y, 1]，满足 X_d = Z_d r_d。"""
    u = np.arange(intrinsics.width, dtype=np.float32)
    v = np.arange(intrinsics.height, dtype=np.float32)[:, None]
    rays = np.empty((*intrinsics.image_shape, 3), dtype=np.float32)

    coeffs = intrinsics.opencv_distortion()
    if coeffs is not None:
        pixels = np.stack(np.broadcast_arrays(u, v), axis=-1).reshape(-1, 1, 2)
        identity = np.eye(3)
        xy = cv2.undistortPointsIter(
            pixels, intrinsics.matrix(), coeffs, identity, identity,
            (cv2.TERM_CRITERIA_COUNT, 10, 0.0),
        )
        rays[..., :2] = xy.reshape(*intrinsics.image_shape, 2)
    else:
        rays[..., 0] = (u - np.float32(intrinsics.ppx)) / np.float32(intrinsics.fx)
        rays[..., 1] = (v - np.float32(intrinsics.ppy)) / np.float32(intrinsics.fy)

    rays[..., 2] = 1
    rays.setflags(write=False)
    return rays

def unproject_depth(rays: np.ndarray, depth_m: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """按深度图的扁平索引取射线，返回同序的深度相机系 XYZ [N, 3]，单位米。"""
    xyz = rays.reshape(-1, 3).take(pixels, axis=0)
    xyz *= depth_m.ravel()[pixels, None]
    return xyz

@dataclass(frozen=True, slots=True)
class DepthProjection:
    """native_m 保存原生 Z_d，color_z_m 保存彩色网格上的最近 Z_c。

    点云模式下，center_pixels 和 center_z_m 按原生像素行序存放彩色图扁平索引和 Z_c。
    """

    native_m: np.ndarray
    color_z_m: np.ndarray
    scale_m: float
    center_pixels: np.ndarray
    center_z_m: np.ndarray

    def color_counts(self) -> np.ndarray:
        # Zarr 沿用原传感器计数尺度，超出 uint16 范围的深度视为无效。
        counts = self.color_z_m / self.scale_m
        np.rint(counts, out=counts)
        counts[counts > np.iinfo(np.uint16).max] = 0
        return counts.astype(np.uint16)

    def color_samples(
        self,
        rectified_rgb: np.ndarray,
        valid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """按原生深度图行序返回可见点的扁平索引和 [N, 3] RGB，颜色范围为 [0, 1]。"""
        assert self.center_pixels.size, "point colors require a cloud projection"

        # 两端复用同一次计算的 Z_c，精确比较既保留并列最近点，又排除 NaN。
        visible = self.center_z_m == self.color_z_m.ravel()[self.center_pixels]
        if valid is not None:
            visible &= valid.ravel()

        depth_pixels = np.flatnonzero(visible)
        colors = rectified_rgb.reshape(-1, 3).take(self.center_pixels[depth_pixels], axis=0)
        return depth_pixels, np.divide(colors, 255.0, dtype=np.float32)

def transform_rays(rays: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """计算 M r_d，按 [3, H, W] 存放以便逐分量连续读取。"""
    # 分块限制临时内存，乘法仍保留标定矩阵的 float64 精度。
    result = np.empty((3, *rays.shape[:2]), dtype=np.float32)
    result_hwc = np.moveaxis(result, 0, -1)
    for start in range(0, len(rays), RAY_BLOCK_ROWS):
        rows = slice(start, start + RAY_BLOCK_ROWS)
        np.matmul(rays[rows], matrix.T, out=result_hwc[rows])
    return result

class DepthProjector:
    """像素中心和四角共用投影式 Z_c [u, v, 1]ᵀ = Z_d K_c R_cd r_d + K_c t_cd。"""

    def __init__(self, camera: CameraSnapshot):
        self.depth = camera.require_depth()
        self.K = camera.color.matrix()
        self.shape = camera.color.image_shape
        self.color = color_rectification(camera.color)

        # P = K_c [R_cd | t_cd] 只依赖标定，预计算后每帧只需代入 Z_d。
        self.rays = depth_rays(self.depth.intrinsics)
        P = self.K @ self.depth.T_color_from_depth[:3]
        self.center_rays = transform_rays(self.rays, P[:, :3])
        self.offset = P[:, 3].astype(np.float32)

        # 角点网格从 (-0.5, -0.5) 起，等价于主点各加半个像素。
        intr = self.depth.intrinsics
        corner_grid = replace(
            intr,
            width=intr.width + 1,
            height=intr.height + 1,
            ppx=intr.ppx + 0.5,
            ppy=intr.ppy + 0.5,
        )
        self.corner_rays = transform_rays(depth_rays(corner_grid), P[:, :3])

        # 避免在控制循环中首次触发 JIT 编译。
        _rasterize(
            np.zeros((1, 1), np.float32), self.center_rays, self.corner_rays, self.offset,
            shape=(1, 1), for_cloud=True,
        )

    def project(self, raw: np.ndarray, *, for_cloud: bool) -> DepthProjection:
        native_m = self.depth.meters(raw)
        color_z_m, center_pixels, center_z_m = _rasterize(
            native_m, self.center_rays, self.corner_rays, self.offset,
            shape=self.shape, for_cloud=for_cloud,
        )
        if self.color.outside is not None:
            color_z_m[self.color.outside] = 0
        return DepthProjection(native_m, color_z_m, self.depth.scale_m, center_pixels, center_z_m)

@njit(cache=True, nogil=True, error_model="numpy")
def _rasterize(depth_m, centers, corners, offset, shape, for_cloud):
    """以四角投影的轴对齐包围盒近似像素覆盖区域。重叠处保留最小正 Z_c，空洞为零。"""
    height, width = shape
    z_buffer_m = np.zeros(shape, np.float32)

    # 仅点云需要按原生像素回查颜色，NaN 标记无有效投影的中心。
    num_centers = depth_m.size if for_cloud else 0
    center_pixels = np.zeros(num_centers, np.intp)
    center_z_m = np.full(num_centers, np.nan, np.float32)

    bu, bv, bz = offset  # b = K_c t_cd
    for row, col in np.ndindex(depth_m.shape):
        z_d = depth_m[row, col]
        z_c = centers[2, row, col] * z_d + bz
        if not (z_d > 0 and 0 < z_c < np.inf):
            continue

        u = np.rint((centers[0, row, col] * z_d + bu) / z_c)
        v = np.rint((centers[1, row, col] * z_d + bv) / z_c)
        if not (0 <= u < width and 0 <= v < height):
            continue

        # 缩小投影时四角之间可能没有整数像素，至少保留取整后的中心。
        left = right = u
        top = bottom = v
        for i, j in ((row, col), (row, col + 1), (row + 1, col), (row + 1, col + 1)):
            corner_z = corners[2, i, j] * z_d + bz
            corner_u = (corners[0, i, j] * z_d + bu) / corner_z
            corner_v = (corners[1, i, j] * z_d + bv) / corner_z
            if not (corner_z > 0 and np.isfinite(corner_u) and np.isfinite(corner_v)):
                break

            left, right = min(left, corner_u), max(right, corner_u)
            top, bottom = min(top, corner_v), max(bottom, corner_v)
        else:
            # 四角都有效才写入，避免只投影部分像素造成错误遮挡。
            if for_cloud:
                depth_idx = row * depth_m.shape[1] + col
                center_pixels[depth_idx] = int(v) * width + int(u)
                center_z_m[depth_idx] = z_c

            # 与彩色图求交后，遍历闭区间内的整数像素中心。
            for y in range(int(max(0, np.ceil(top))), int(min(height - 1, bottom)) + 1):
                for x in range(int(max(0, np.ceil(left))), int(min(width - 1, right)) + 1):
                    if not z_buffer_m[y, x] or z_c < z_buffer_m[y, x]:
                        z_buffer_m[y, x] = z_c

    return z_buffer_m, center_pixels, center_z_m
