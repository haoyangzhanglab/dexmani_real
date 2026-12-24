"""相机参数、针孔图像矫正与原始 RGB-D 反投影。"""

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

import numpy as np

from dexmani_real.geometry.pose import validate_rigid_transform

NATIVE_RGBD = "native_depth_rgbd"


def parse_camera_matrix(values) -> np.ndarray:
    """读取 pinhole K；容纳序列化误差并规范为 float64 矩阵。"""
    values = np.asarray(values)
    if values.dtype.kind not in "fiu":
        raise ValueError("camera intrinsics must contain numeric values")
    matrix = values.astype(np.float64).reshape(3, 3)
    pinhole = np.array([[matrix[0, 0], 0, matrix[0, 2]], [0, matrix[1, 1], matrix[1, 2]], [0, 0, 1]])
    if (
        not np.isfinite(matrix).all()
        or min(matrix[0, 0], matrix[1, 1]) <= 0
        or not np.allclose(matrix, pinhole, rtol=0, atol=1e-9)
    ):
        raise ValueError("camera intrinsics must be a finite pinhole matrix")
    return pinhole


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float
    distortion_model: str
    distortion_coeffs: tuple[float, float, float, float, float]

    def __post_init__(self) -> None:
        if any(type(v) is not int or v <= 0 for v in (self.width, self.height)):
            raise ValueError("camera width and height must be positive integers")
        if not np.isfinite((self.fx, self.fy, self.ppx, self.ppy)).all() or min(self.fx, self.fy) <= 0:
            raise ValueError("camera intrinsics must be finite with positive focal lengths")
        if not isinstance(self.distortion_model, str) or not self.distortion_model:
            raise ValueError("camera distortion model must be a nonempty string")
        coeffs = np.asarray(self.distortion_coeffs)
        if coeffs.shape != (5,) or coeffs.dtype.kind not in "fiu" or not np.isfinite(coeffs).all():
            raise ValueError("distortion_coeffs must contain five finite values")
        object.__setattr__(self, "distortion_coeffs", tuple(map(float, coeffs)))

    @property
    def has_distortion(self) -> bool:
        if self.distortion_model == "distortion.none":
            return False
        if self.distortion_model == "distortion.brown_conrady":
            return any(self.distortion_coeffs)
        raise ValueError(f"unsupported camera distortion model {self.distortion_model!r}")

    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.ppx], [0.0, self.fy, self.ppy], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass(frozen=True)
class DepthCalibration:
    """原生 Z16 深度流。尺度为米/计数，刚体变换的平移为米。"""

    intrinsics: CameraIntrinsics
    scale_m: float
    T_color_from_depth: np.ndarray

    def __post_init__(self) -> None:
        if not np.isfinite(self.scale_m) or self.scale_m <= 0:
            raise ValueError("depth scale must be finite and positive")
        transform = validate_rigid_transform(self.T_color_from_depth, label="T_color_from_depth")
        transform.setflags(write=False)
        object.__setattr__(self, "T_color_from_depth", transform)

    def meters(self, raw: np.ndarray) -> np.ndarray:
        k = self.intrinsics
        if raw.dtype != np.uint16 or raw.shape != (k.height, k.width):
            raise ValueError("expected native uint16 depth matching depth intrinsics")
        return np.multiply(raw, self.scale_m, dtype=np.float32)


@dataclass(frozen=True)
class CameraSnapshot:
    """相机固定参数。纯 RGB 模式没有深度标定，未标定手眼时仍可投影到彩色系。"""

    serial: str
    color: CameraIntrinsics
    depth: DepthCalibration | None
    T_xarm_base_from_color: np.ndarray | None

    def __post_init__(self):
        if not isinstance(self.serial, str) or not self.serial.strip():
            raise ValueError("camera serial must be nonempty")
        if self.T_xarm_base_from_color is not None:
            transform = validate_rigid_transform(self.T_xarm_base_from_color, label="T_xarm_base_from_color")
            transform.setflags(write=False)
            object.__setattr__(self, "T_xarm_base_from_color", transform)

    def require_depth(self) -> DepthCalibration:
        if self.depth is None:
            raise ValueError("native depth calibration required")
        return self.depth

    @property
    def T_xarm_base_from_depth(self) -> np.ndarray:
        if self.T_xarm_base_from_color is None:
            raise ValueError("depth in base requires camera extrinsics")
        return self.T_xarm_base_from_color @ self.require_depth().T_color_from_depth


@lru_cache(maxsize=1)
def init_undistort_maps(intrinsics: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray] | None:
    """固定 K、分辨率和 optical 轴的针孔网格；None 表示恒等映射。"""
    if not intrinsics.has_distortion:
        return None
    import cv2

    matrix = intrinsics.matrix()
    maps = cv2.initUndistortRectifyMap(
        matrix,
        np.asarray(intrinsics.distortion_coeffs),
        np.eye(3),
        matrix,
        (intrinsics.width, intrinsics.height),
        cv2.CV_32FC1,
    )
    for grid in maps:
        grid.setflags(write=False)
    return maps


def pinhole_rgb(rgb: np.ndarray, maps: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    if maps is None:
        return rgb
    import cv2

    return cv2.remap(rgb, *maps, interpolation=cv2.INTER_LINEAR)


def camera_features(*, intrinsic: np.ndarray | None, base_from_color: np.ndarray | None) -> dict[str, np.ndarray]:
    values = {}
    if intrinsic is not None:
        values["camera_intrinsic"] = np.asarray(intrinsic, dtype=np.float32).ravel()
    if base_from_color is not None:
        # Raw 保存 color → base，策略使用其逆变换 base → color 的 [R | t]。
        rotation = base_from_color[:3, :3].T
        translation = -rotation @ base_from_color[:3, 3]
        values["camera_extrinsic"] = np.column_stack((rotation, translation)).astype(np.float32).ravel()
    for name, vector in values.items():
        if not np.isfinite(vector).all():
            raise ValueError(f"nonfinite camera parameter: {name}")
    return values


@lru_cache(maxsize=2)
def depth_rays(intrinsics: CameraIntrinsics) -> np.ndarray:
    """用一行横坐标和一列纵坐标生成当前相机的单位深度射线。"""
    width, height = intrinsics.width, intrinsics.height
    u = np.arange(width, dtype=np.float32)
    v = np.arange(height, dtype=np.float32)[:, None]
    x = xd = (u - np.float32(intrinsics.ppx)) / np.float32(intrinsics.fx)
    y = yd = (v - np.float32(intrinsics.ppy)) / np.float32(intrinsics.fy)
    if intrinsics.has_distortion:
        # 与 librealsense 一致，固定点迭代反解 Brown-Conrady 畸变。
        k1, k2, p1, p2, k3 = map(np.float32, intrinsics.distortion_coeffs)
        for _ in range(10):
            r2 = x * x + y * y
            radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            delta_x = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            delta_y = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            x = (xd - delta_x) / radial
            y = (yd - delta_y) / radial
    rays = np.empty((height, width, 3), dtype=np.float32)
    rays[..., 0], rays[..., 1], rays[..., 2] = x, y, 1
    rays.setflags(write=False)
    return rays


@dataclass(frozen=True)
class DepthProjection:
    """同一帧的原生深度、彩色光轴深度，以及在两个网格上对应的可见像素。"""

    native_m: np.ndarray
    color_z_m: np.ndarray
    scale_m: float
    depth_pixels: np.ndarray
    color_pixels: np.ndarray

    def color_counts(self) -> np.ndarray:
        """Zarr 保留 uint16 和原计数尺度，无效或不可表示的深度写零。"""
        counts = np.rint(self.color_z_m / self.scale_m)
        counts[counts > np.iinfo(np.uint16).max] = 0
        return counts.astype(np.uint16)

    def color_samples(self, rectified_rgb: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """在深度网格上筛选，在彩色针孔网格上取色。"""
        if rectified_rgb.shape != (*self.color_z_m.shape, 3) or rectified_rgb.dtype != np.uint8:
            raise ValueError("expected uint8 RGB matching color intrinsics")
        keep = valid.ravel()[self.depth_pixels]
        colors = rectified_rgb.reshape(-1, 3).take(self.color_pixels[keep], axis=0)
        return self.depth_pixels[keep], colors.astype(np.float32) / 255.0


def transform_rays(rays: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """对深度射线施加线性变换，按轴连续存储为 float32[3, H, W]。"""
    return np.ascontiguousarray(np.moveaxis(rays @ matrix.T, -1, 0), dtype=np.float32)


class DepthProjector:
    """预计算原生深度射线。三维坐标始终来自深度网格，仅配色和针孔深度图需要栅格化。"""

    def __init__(self, camera: CameraSnapshot):
        self.depth = camera.require_depth()
        self.color = camera.color
        self.maps = init_undistort_maps(camera.color)
        self.outside_color = None
        if self.maps is not None:
            mx, my = self.maps
            self.outside_color = (
                (mx < 0) | (mx > self.color.width - 1) | (my < 0) | (my > self.color.height - 1)
            ).ravel()
        self.rays = depth_rays(self.depth.intrinsics)
        # K_c (R_cd ray_d Z_d + t_cd)，第三行给出彩色光轴深度 Z_c。
        self.proj = camera.color.matrix() @ self.depth.T_color_from_depth[:3]
        self.uvw = transform_rays(self.rays, self.proj[:, :3])
        self.offset = self.proj[:, 3, None, None].astype(np.float32)

    @cached_property
    def _corners(self) -> np.ndarray:
        # 相邻深度像素共享角射线，各自使用自己的 Z_d。
        k = self.depth.intrinsics
        grid = replace(k, width=k.width + 1, height=k.height + 1, ppx=k.ppx + 0.5, ppy=k.ppy + 0.5)
        return transform_rays(depth_rays(grid), self.proj[:, :3])

    def project(self, raw: np.ndarray) -> DepthProjection:
        """先在整帧判断遮挡，再由调用方裁剪工作区和桌面。"""
        depth_m = self.depth.meters(raw)
        pixels, centers, depths, top_left, span_x, span_y = self._footprints(depth_m)
        nearest = _nearest_surface(self.color, top_left, span_x, span_y, depths)
        if self.outside_color is not None:
            nearest[self.outside_color] = 0
        # 同一条可见性索引保留原生点与颜色的对应关系，等深时保留所有命中点。
        visible = np.flatnonzero(depths == nearest[centers])
        return DepthProjection(
            depth_m,
            nearest.reshape(self.color.height, self.color.width),
            self.depth.scale_m,
            pixels[visible],
            centers[visible],
        )

    def _footprints(self, depth_m: np.ndarray) -> tuple[np.ndarray, ...]:
        """返回有效深度像素、投影中心、光轴深度和覆盖矩形。栅格化前释放整帧的角点坐标。"""
        color = self.color
        coords = self.uvw * depth_m
        coords += self.offset
        u, v, z = coords
        # 空洞和相机后方的点不会进入栅格。整行相除避免逐像素对不规则空洞做分支。
        with np.errstate(divide="ignore", invalid="ignore"):
            coords[:2] /= z
            np.rint(coords[:2], out=coords[:2])
            low, high, valid = self._pixel_bounds(depth_m)
        valid &= (z > 0) & np.isfinite(z) & (u >= 0) & (u < color.width) & (v >= 0) & (v < color.height)

        pixels = np.flatnonzero(valid)
        depths = z.ravel()[pixels]
        x, left, span_x = _pixel_span(u, low[0], high[0], pixels, color.width)
        y, top, span_y = _pixel_span(v, low[1], high[1], pixels, color.height)
        centers = np.multiply(y, color.width, dtype=np.intp) + x
        top_left = np.multiply(top, color.width, dtype=np.intp) + left
        return pixels, centers, depths, top_left, span_x, span_y

    def _pixel_bounds(self, depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """按四角投影估计覆盖范围，任一角在相机后方时舍弃整个深度像素。"""
        valid = depth_m > 0
        height, width = depth_m.shape
        low = np.full((2, height, width), np.inf, dtype=np.float32)
        high = -low
        corner = np.empty_like(self.uvw)
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
            rays = self._corners[:, dy : dy + height, dx : dx + width]
            np.multiply(rays, depth_m, out=corner)
            corner += self.offset
            valid &= corner[2] > 0
            corner[:2] /= corner[2]
            np.minimum(low, corner[:2], out=low)
            np.maximum(high, corner[:2], out=high)
        valid &= np.isfinite(low[0]) & np.isfinite(low[1]) & np.isfinite(high[0]) & np.isfinite(high[1])
        return low, high, valid


def _pixel_span(
    center: np.ndarray, low: np.ndarray, high: np.ndarray, pixels: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """缩小时仍须保留中心采样，放大时仅覆盖彩色图内的像素。"""
    center = center.ravel()[pixels]
    # 高级索引已产生独立数组，原地裁剪可避免再分配两组全图范围。
    first = low.ravel()[pixels]
    last = high.ravel()[pixels]
    np.ceil(first, out=first)
    np.floor(last, out=last)
    np.maximum(first, 0, out=first)
    np.minimum(first, center, out=first)
    np.minimum(last, size - 1, out=last)
    np.maximum(last, center, out=last)
    last -= first
    return center.astype(np.int32), first.astype(np.int32), last.astype(np.int32)


def _nearest_surface(
    color: CameraIntrinsics, row_start: np.ndarray, span_x: np.ndarray, span_y: np.ndarray, depths: np.ndarray
) -> np.ndarray:
    """同一彩色像素被多个深度像素覆盖时，仅保留最近的表面。"""
    nearest = np.full(color.height * color.width, np.inf, dtype=np.float32)
    while row_start.size:
        np.minimum.at(nearest, row_start, depths)
        # 大多数投影只覆盖一个采样点，向右或向下扩展时只需保留仍有覆盖的像素。
        wider = np.flatnonzero(span_x > 0)
        dx = 1
        while wider.size:
            np.minimum.at(nearest, row_start[wider] + dx, depths[wider])
            wider = wider[span_x[wider] > dx]
            dx += 1

        taller = np.flatnonzero(span_y > 0)
        row_start = row_start[taller] + color.width
        span_x = span_x[taller]
        span_y = span_y[taller] - 1
        depths = depths[taller]
    nearest[~np.isfinite(nearest)] = 0
    return nearest
