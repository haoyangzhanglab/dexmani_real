from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Annotated
import cv2
import numpy as np
from numba import njit
from pydantic import StrictFloat, StringConstraints
from pydantic.dataclasses import dataclass as validated
from dexmani_real.configs import RULES, Count, Positive
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.utils import reject_if, require, require_value

NATIVE_RGBD = "native_depth_rgbd"

@validated(config=RULES, frozen=True)
class CameraIntrinsics:
    width: Count
    height: Count
    fx: Positive
    fy: Positive
    ppx: StrictFloat
    ppy: StrictFloat
    distortion_model: Annotated[str, StringConstraints(pattern=r"^distortion\.(none|brown_conrady)$")]
    distortion_coeffs: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat, StrictFloat]

    @property
    def has_distortion(self) -> bool:
        return self.distortion_model != "distortion.none" and any(self.distortion_coeffs)

    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.ppx], [0.0, self.fy, self.ppy], [0.0, 0.0, 1.0]], dtype=np.float64)

@dataclass(frozen=True)
class DepthCalibration:
    intrinsics: CameraIntrinsics
    scale_m: float
    T_color_from_depth: np.ndarray

    def __post_init__(self) -> None:
        reject_if(not np.isfinite(self.scale_m) or self.scale_m <= 0, "depth scale must be finite and positive")
        transform = validate_rigid_transform(self.T_color_from_depth, label="T_color_from_depth")
        object.__setattr__(self, "T_color_from_depth", transform)

    def meters(self, raw: np.ndarray) -> np.ndarray:
        intrinsics = self.intrinsics
        reject_if(
            raw.dtype != np.uint16 or raw.shape != (intrinsics.height, intrinsics.width),
            "invalid native uint16 depth",
        )
        return np.multiply(raw, self.scale_m, dtype=np.float32)

@dataclass(frozen=True)
class CameraSnapshot:
    """相机固定参数。纯 RGB 模式没有深度标定，未标定手眼时仍可投影到彩色系。"""

    serial: str
    color: CameraIntrinsics
    depth: DepthCalibration | None
    T_xarm_base_from_color: np.ndarray | None

    def __post_init__(self):
        require(isinstance(self.serial, str) and self.serial.strip(), "camera serial must be nonempty")
        if self.T_xarm_base_from_color is not None:
            transform = validate_rigid_transform(self.T_xarm_base_from_color, label="T_xarm_base_from_color")
            object.__setattr__(self, "T_xarm_base_from_color", transform)

    def require_depth(self) -> DepthCalibration:
        return require_value(self.depth, "native depth calibration required")

    @property
    def T_xarm_base_from_depth(self) -> np.ndarray:
        base_from_color = require_value(self.T_xarm_base_from_color, "depth in base requires camera extrinsics")
        return base_from_color @ self.require_depth().T_color_from_depth

@lru_cache(maxsize=1)
def init_undistort_maps(intrinsics: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray] | None:
    """固定 K、分辨率和 optical 轴的针孔网格；None 表示恒等映射。"""
    if not intrinsics.has_distortion:
        return None
    matrix = intrinsics.matrix()
    coeffs, size = np.asarray(intrinsics.distortion_coeffs), (intrinsics.width, intrinsics.height)
    maps = cv2.initUndistortRectifyMap(matrix, coeffs, np.eye(3), matrix, size, cv2.CV_32FC1)
    for grid in maps:
        grid.setflags(write=False)
    return maps

def pinhole_rgb(rgb: np.ndarray, maps: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    return rgb if maps is None else cv2.remap(rgb, *maps, interpolation=cv2.INTER_LINEAR)

def camera_features(fields, camera: CameraSnapshot) -> dict[str, np.ndarray]:
    values = {}
    if "camera_intrinsic" in fields:
        values["camera_intrinsic"] = camera.color.matrix().astype(np.float32).ravel()
    if "camera_extrinsic" in fields:
        base_from_color = require_value(camera.T_xarm_base_from_color, "missing camera extrinsics")
        # Raw 保存 color → base，策略使用逆变换 base → color 的 [R | t]。
        rotation = base_from_color[:3, :3].T
        translation = -rotation @ base_from_color[:3, 3]
        values["camera_extrinsic"] = np.column_stack((rotation, translation)).astype(np.float32).ravel()

    for name, vector in values.items():
        require(np.isfinite(vector).all(), f"nonfinite camera parameter: {name}")
    return values

@lru_cache(maxsize=2)
def depth_rays(intrinsics: CameraIntrinsics) -> np.ndarray:
    # 保持 float32 运算顺序，角点处的舍入会改变覆盖到的彩色像素。
    u = np.arange(intrinsics.width, dtype=np.float32)
    x = xd = (u - np.float32(intrinsics.ppx)) / np.float32(intrinsics.fx)
    v = np.arange(intrinsics.height, dtype=np.float32)[:, None]
    y = yd = (v - np.float32(intrinsics.ppy)) / np.float32(intrinsics.fy)

    if intrinsics.has_distortion:
        # 与 librealsense 的 Brown-Conrady 反解保持一致。
        k1, k2, p1, p2, k3 = map(np.float32, intrinsics.distortion_coeffs)
        for _ in range(10):
            r2 = x * x + y * y
            radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            delta_x = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            delta_y = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            x, y = (xd - delta_x) / radial, (yd - delta_y) / radial

    rays = np.stack(np.broadcast_arrays(x, y, np.float32(1)), axis=-1)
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
        counts = np.rint(self.color_z_m / self.scale_m)
        counts[counts > np.iinfo(np.uint16).max] = 0
        return counts.astype(np.uint16)

    def color_samples(self, rectified_rgb: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        require(
            rectified_rgb.shape == (*self.color_z_m.shape, 3) and rectified_rgb.dtype == np.uint8,
            "invalid RGB layout",
        )
        # 在彩色网格判定遮挡，再按原生深度索引取点。等深保留，无效中心为 NaN。
        visible = self.center_z_m == self.color_z_m.ravel()[self.center_pixels]
        depth_pixels = np.flatnonzero(visible & valid.ravel())
        colors = rectified_rgb.reshape(-1, 3).take(self.center_pixels[depth_pixels], axis=0)
        return depth_pixels, colors.astype(np.float32) / 255.0

def transform_rays(rays: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    # 栅格化按 [3, H, W] 读取射线，同一分量在内存中连续。
    return np.ascontiguousarray(np.moveaxis(rays @ matrix.T, -1, 0), dtype=np.float32)

class DepthProjector:
    """预计算原生深度射线。三维坐标始终来自深度网格，仅配色和针孔深度图需要栅格化。"""

    def __init__(self, camera: CameraSnapshot):
        self.depth, self.color = camera.require_depth(), camera.color
        self.maps, self.outside_color = init_undistort_maps(camera.color), None
        if self.maps is not None:
            mx, my = self.maps
            self.outside_color = (
                (mx < 0) | (mx > self.color.width - 1)
                | (my < 0) | (my > self.color.height - 1)
            ).ravel()

        # K_c (R_cd ray_d Z_d + t_cd) 的第三分量为彩色相机光轴深度。
        self.rays = depth_rays(self.depth.intrinsics)
        projection = camera.color.matrix() @ self.depth.T_color_from_depth[:3]
        self.uvw, self.offset = (
            transform_rays(self.rays, projection[:, :3]),
            projection[:, 3].astype(np.float32),
        )

        # 主点平移半个像素，在同一相机模型下得到像素四角的射线。
        k = self.depth.intrinsics
        corner_grid = replace(k, width=k.width + 1, height=k.height + 1, ppx=k.ppx + 0.5, ppy=k.ppy + 0.5)
        self.corners = transform_rays(depth_rays(corner_grid), projection[:, :3])
        self.shape = self.color.height, self.color.width

        # 避免在控制循环中首次触发 JIT 编译。
        _rasterize(np.zeros((1, 1), np.float32), self.uvw, self.corners, self.offset, (1, 1))

    def project(self, raw: np.ndarray) -> DepthProjection:
        native_m = self.depth.meters(raw)
        color_z_m, center_pixels, center_z_m = _rasterize(native_m, self.uvw, self.corners, self.offset, self.shape)
        if self.outside_color is not None:
            color_z_m.ravel()[self.outside_color] = 0
        return DepthProjection(native_m, color_z_m, self.depth.scale_m, center_pixels, center_z_m)

@njit(cache=True, nogil=True, error_model="numpy")
def _rasterize(depth, rays, corners, offset, shape):
    """每个深度像素按四角射线投影到彩色网格。覆盖区包含取整后的中心，重叠时保留最小光轴深度。"""
    height, width = shape
    z_buffer = np.zeros(shape, np.float32)
    center_pixels, center_z = np.zeros(depth.size, np.intp), np.full(depth.size, np.nan, np.float32)
    tx, ty, tz = offset

    for i, j in np.ndindex(depth.shape):
        d = depth[i, j]
        color_z = rays[2, i, j] * d + tz
        if not (d > 0 and 0 < color_z < np.inf):
            continue
        u, v = (
            np.rint((rays[0, i, j] * d + tx) / color_z),
            np.rint((rays[1, i, j] * d + ty) / color_z),
        )
        if not (0 <= u < width and 0 <= v < height):
            continue

        left = right = u
        top = bottom = v
        for y, x in ((i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)):
            corner_z = corners[2, y, x] * d + tz
            corner_u, corner_v = (
                (corners[0, y, x] * d + tx) / corner_z,
                (corners[1, y, x] * d + ty) / corner_z,
            )
            if not (corner_z > 0 and np.isfinite(corner_u) and np.isfinite(corner_v)):
                break
            left, right = min(left, corner_u), max(right, corner_u)
            top, bottom = min(top, corner_v), max(bottom, corner_v)
        else:
            depth_idx = i * depth.shape[1] + j
            center_pixels[depth_idx], center_z[depth_idx] = int(v) * width + int(u), color_z

            for y in range(int(max(0, np.ceil(top))), int(min(height - 1, bottom)) + 1):
                for x in range(int(max(0, np.ceil(left))), int(min(width - 1, right)) + 1):
                    if not z_buffer[y, x] or color_z < z_buffer[y, x]:
                        z_buffer[y, x] = color_z
    return z_buffer, center_pixels, center_z
