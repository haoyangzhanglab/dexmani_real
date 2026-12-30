from dataclasses import dataclass, replace
from functools import lru_cache
import cv2
import numpy as np
from numba import njit
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot

@lru_cache(maxsize=1)
def init_undistort_maps(intrinsics: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray] | None:
    """去畸变时保持内参、分辨率和光轴不变。无需校正时返回 None。"""
    if not intrinsics.has_distortion:
        return None

    K = intrinsics.matrix()
    coeffs = np.asarray(intrinsics.distortion_coeffs)
    size = intrinsics.width, intrinsics.height
    maps = cv2.initUndistortRectifyMap(K, coeffs, np.eye(3), K, size, cv2.CV_32FC1)
    for grid in maps:
        grid.setflags(write=False)
    return maps

def rectify_color(image: np.ndarray, maps: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    return image if maps is None else cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR)

@lru_cache(maxsize=2)
def depth_rays(intrinsics: CameraIntrinsics) -> np.ndarray:
    """原生深度像素对应的 [x, y, 1] 射线，中心和角点共用同一相机模型。"""
    u = np.arange(intrinsics.width, dtype=np.float32)
    v = np.arange(intrinsics.height, dtype=np.float32)[:, None]
    rays = np.empty((intrinsics.height, intrinsics.width, 3), dtype=np.float32)
    if intrinsics.has_distortion:
        pixels = np.stack(np.broadcast_arrays(u, v), axis=-1).reshape(-1, 1, 2)
        identity = np.eye(3)
        xy = cv2.undistortPointsIter(
            pixels, intrinsics.matrix(), np.asarray(intrinsics.distortion_coeffs),
            identity, identity, (cv2.TERM_CRITERIA_COUNT, 10, 0.0),
        )
        rays[..., :2] = xy.reshape(intrinsics.height, intrinsics.width, 2)
    else:
        rays[..., 0] = (u - np.float32(intrinsics.ppx)) / np.float32(intrinsics.fx)
        rays[..., 1] = (v - np.float32(intrinsics.ppy)) / np.float32(intrinsics.fy)
    rays[..., 2] = 1
    rays.setflags(write=False)
    return rays

@dataclass(frozen=True)
class DepthProjection:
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
        self, rectified_rgb: np.ndarray, valid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.center_pixels.size, "point colors require a cloud projection"

        # 在彩色网格判定遮挡，再按原生深度索引取点。等深保留，无效中心为 NaN。
        visible = self.center_z_m == self.color_z_m.ravel()[self.center_pixels]
        if valid is not None:
            visible &= valid.ravel()

        depth_pixels = np.flatnonzero(visible)
        colors = rectified_rgb.reshape(-1, 3).take(self.center_pixels[depth_pixels], axis=0)
        return depth_pixels, np.divide(colors, 255.0, dtype=np.float32)

def transform_rays(rays: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    # 栅格化按 [3, H, W] 读取射线，同一分量在内存中连续。
    return np.ascontiguousarray(np.moveaxis(rays @ matrix.T, -1, 0), dtype=np.float32)

class DepthProjector:
    """预计算原生深度射线。三维坐标始终来自深度网格，仅配色和针孔深度图需要栅格化。"""

    def __init__(self, camera: CameraSnapshot):
        self.depth = camera.require_depth()
        self.K = camera.color.matrix()
        self.shape = camera.color.height, camera.color.width
        self.maps = init_undistort_maps(camera.color)
        self.outside_color = None
        if self.maps is not None:
            mx, my = self.maps
            self.outside_color = (
                (mx < 0) | (mx > camera.color.width - 1)
                | (my < 0) | (my > camera.color.height - 1)
            ).ravel()

        # K_c (R_cd ray_d Z_d + t_cd) 的第三分量为彩色相机光轴深度。
        self.rays = depth_rays(self.depth.intrinsics)
        projection = self.K @ self.depth.T_color_from_depth[:3]
        self.uvw = transform_rays(self.rays, projection[:, :3])
        self.offset = projection[:, 3].astype(np.float32)

        # 主点平移半个像素，在同一相机模型下得到像素四角的射线。
        intr = self.depth.intrinsics
        corner_grid = replace(
            intr,
            width=intr.width + 1, height=intr.height + 1,
            ppx=intr.ppx + 0.5, ppy=intr.ppy + 0.5,
        )
        self.corners = transform_rays(depth_rays(corner_grid), projection[:, :3])

        # 避免在控制循环中首次触发 JIT 编译。
        _rasterize(np.zeros((1, 1), np.float32), self.uvw, self.corners, self.offset, (1, 1), True)

    def project(self, raw: np.ndarray, *, for_cloud: bool = True) -> DepthProjection:
        native_m = self.depth.meters(raw)
        color_z_m, center_pixels, center_z_m = _rasterize(
            native_m, self.uvw, self.corners, self.offset, self.shape, for_cloud,
        )
        if self.outside_color is not None:
            color_z_m.ravel()[self.outside_color] = 0
        return DepthProjection(native_m, color_z_m, self.depth.scale_m, center_pixels, center_z_m)

@njit(cache=True, nogil=True, error_model="numpy")
def _rasterize(depth, rays, corners, offset, shape, for_cloud):
    """每个深度像素按四角射线投影到彩色网格。覆盖区包含取整后的中心，重叠时保留最小光轴深度。"""
    height, width = shape
    z_buffer_m = np.zeros(shape, np.float32)

    # 只有点云取色需要从原生深度像素回查遮挡和颜色。
    count = depth.size if for_cloud else 0
    center_pixels = np.zeros(count, np.intp)
    center_z_m = np.full(count, np.nan, np.float32)

    tx, ty, tz = offset
    for i, j in np.ndindex(depth.shape):
        depth_z_m = depth[i, j]
        color_z_m = rays[2, i, j] * depth_z_m + tz
        if not (depth_z_m > 0 and 0 < color_z_m < np.inf):
            continue

        u = np.rint((rays[0, i, j] * depth_z_m + tx) / color_z_m)
        v = np.rint((rays[1, i, j] * depth_z_m + ty) / color_z_m)
        if not (0 <= u < width and 0 <= v < height):
            continue

        left = right = u
        top = bottom = v
        for y, x in ((i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)):
            corner_z_m = corners[2, y, x] * depth_z_m + tz
            corner_u = (corners[0, y, x] * depth_z_m + tx) / corner_z_m
            corner_v = (corners[1, y, x] * depth_z_m + ty) / corner_z_m
            if not (corner_z_m > 0 and np.isfinite(corner_u) and np.isfinite(corner_v)):
                break
            left, right = min(left, corner_u), max(right, corner_u)
            top, bottom = min(top, corner_v), max(bottom, corner_v)
        else:
            # 四角都有效才写入，避免只投影部分像素造成错误遮挡。
            if for_cloud:
                depth_idx = i * depth.shape[1] + j
                center_pixels[depth_idx], center_z_m[depth_idx] = int(v) * width + int(u), color_z_m

            for y in range(int(max(0, np.ceil(top))), int(min(height - 1, bottom)) + 1):
                for x in range(int(max(0, np.ceil(left))), int(min(width - 1, right)) + 1):
                    if not z_buffer_m[y, x] or color_z_m < z_buffer_m[y, x]:
                        z_buffer_m[y, x] = color_z_m

    return z_buffer_m, center_pixels, center_z_m
