"""基座系桌面标定。RANSAC 选内点，最小二乘拟合，结果用于场景点云去桌面。"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from dexmani_real.devices.camera import RealSenseCamera
from dexmani_real.geometry.camera import NATIVE_RGBD, CameraSnapshot, depth_rays
from dexmani_real.perception.pointcloud import filter_depth
from dexmani_real.utils.io import write_json

TABLE_CALIBRATION_FRAMES = 30
INLIER_DISTANCE_M = 0.006
MAX_TILT_DEG = 20.0
MIN_INLIER_POINTS = 1000
MIN_INLIER_RATIO = 0.20
MAX_POINTS_PER_FRAME = 30_000


@dataclass(frozen=True)
class TablePlaneFit:
    plane_abcd: tuple[float, float, float, float]
    inlier_ratio: float
    rms_residual_m: float
    tilt_deg: float


def _least_squares_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    center = np.mean(points, axis=0, dtype=np.float64)
    centered = points - center
    covariance = centered.T @ centered / len(points)
    _, eigenvectors = np.linalg.eigh(covariance)
    normal = eigenvectors[:, 0]
    if normal[2] < 0:
        normal = -normal
    return normal, -float(normal @ center)


def _ransac_inliers(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # 每组独立无放回抽样，保留固定种子的候选顺序。批量求法向，逐平面打分以限制内存。
    triples = [rng.choice(len(points), 3, replace=False) for _ in range(500)]
    a, b, c = points[triples].transpose(1, 0, 2)
    min_normal_z = np.cos(np.deg2rad(MAX_TILT_DEG))
    best_mask: np.ndarray | None = None
    best_score = (0, -np.inf)
    for origin, normal in zip(a, np.cross(b - a, c - a), strict=True):
        norm = np.linalg.norm(normal)
        if norm <= 1e-12 or abs(normal[2]) / norm < min_normal_z:
            continue
        normal /= norm
        residual = np.abs(points @ normal - normal @ origin)
        inlier = residual <= INLIER_DISTANCE_M
        count = int(np.count_nonzero(inlier))
        # 优先内点数，平局时选择平均误差较小的模型。
        if count >= max(MIN_INLIER_POINTS, best_score[0]):
            score = count, -float(np.mean(residual[inlier]))
            if score > best_score:
                best_score, best_mask = score, inlier

    if best_mask is None:
        raise ValueError("no table plane met the minimum inlier count")
    if best_score[0] / len(points) < MIN_INLIER_RATIO:
        raise ValueError("dominant horizontal plane has insufficient support")
    return best_mask


def fit_table_plane(points_base: np.ndarray) -> TablePlaneFit:
    """在基座系 XYZ 点上选取主平面，再用内点迭代拟合并检查倾角。"""
    max_evaluated_points = 60_000
    points = np.asarray(points_base, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_base must have shape [N,3]")
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < MIN_INLIER_POINTS:
        raise ValueError("not enough finite points for table calibration")

    rng = np.random.default_rng(0)
    if len(points) > max_evaluated_points:
        points = points[rng.choice(len(points), size=max_evaluated_points, replace=False)]

    inlier = _ransac_inliers(points, rng)
    for _ in range(3):
        normal, offset = _least_squares_plane(points[inlier])
        residual = np.abs(points @ normal + offset)
        inlier = residual <= INLIER_DISTANCE_M
        inlier_count = int(np.count_nonzero(inlier))
        if inlier_count < MIN_INLIER_POINTS:
            raise ValueError("refined table plane lost required support")
    inlier_ratio = inlier_count / len(points)
    if inlier_ratio < MIN_INLIER_RATIO:
        raise ValueError("final table plane has insufficient support")
    tilt_deg = float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))
    if tilt_deg > MAX_TILT_DEG:
        raise ValueError("refined table plane exceeds maximum tilt")
    return TablePlaneFit(
        plane_abcd=(float(normal[0]), float(normal[1]), float(normal[2]), offset),
        inlier_ratio=inlier_ratio,
        rms_residual_m=float(np.sqrt(np.mean(np.square(residual[inlier])))),
        tilt_deg=tilt_deg,
    )


def fit_table_from_depth(
    depth_frames: Iterable[np.ndarray], camera: CameraSnapshot, xy_bounds: np.ndarray
) -> TablePlaneFit:
    """反投影已去重的深度帧。每帧等距取点，限制高分辨率图像的计算量。"""
    depth = camera.require_depth()
    transform = camera.T_xarm_base_from_depth
    rays = depth_rays(depth.intrinsics)
    lower_xy, upper_xy = xy_bounds
    point_batches: list[np.ndarray] = []
    for depth_raw in depth_frames:
        depth_m = depth.meters(depth_raw)
        valid = filter_depth(depth_m)
        points = (rays[valid] * depth_m[valid, None]) @ transform[:3, :3].T + transform[:3, 3]
        # 标定仅限制 XY；Z 边界会单侧截断桌面噪声并偏移拟合高度。
        xy = points[:, :2]
        points = points[np.all((xy >= lower_xy) & (xy <= upper_xy), axis=1)]
        if len(points) > MAX_POINTS_PER_FRAME:
            indices = np.linspace(0, len(points) - 1, MAX_POINTS_PER_FRAME, dtype=np.intp)
            points = points[indices]
        point_batches.append(points)
    return fit_table_plane(np.concatenate(point_batches))


def save_table_plane(path: str | Path, fit: TablePlaneFit, camera: CameraSnapshot, xy_bounds: np.ndarray) -> None:
    assert camera.T_xarm_base_from_color is not None
    depth = camera.require_depth()
    stats = asdict(fit)
    a, b, c, d = stats.pop("plane_abcd")
    write_json(
        {
            "a": a,
            "b": b,
            "c": c,
            "d": d,
            "fit": stats,
            "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
            "camera_serial": camera.serial,
            "depth_geometry": NATIVE_RGBD,
            "depth_intrinsics": asdict(depth.intrinsics),
            "depth_scale_m": depth.scale_m,
            "T_color_from_depth": depth.T_color_from_depth.tolist(),
            "T_base_from_camera": camera.T_xarm_base_from_color.tolist(),
            "xy_bounds_m": xy_bounds.tolist(),
        },
        path,
    )


def collect_table_plane(camera: RealSenseCamera, snapshot: CameraSnapshot, xy_bounds: np.ndarray) -> TablePlaneFit:
    """每个深度源帧只参与一次拟合，即使它与多张彩色图配对。"""
    depth_frames: dict[int, np.ndarray] = {}
    while len(depth_frames) < TABLE_CALIBRATION_FRAMES:
        frame = camera.wait_for_frame()
        assert frame.depth_frame_number is not None and frame.depth is not None
        depth_frames.setdefault(frame.depth_frame_number, frame.depth)
    return fit_table_from_depth(depth_frames.values(), snapshot, xy_bounds)
