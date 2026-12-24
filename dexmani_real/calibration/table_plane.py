"""基座系桌面标定。RANSAC 选内点，最小二乘拟合，结果用于场景点云去桌面。"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np

from dexmani_real.cameras.realsense import RealSenseCamera
from dexmani_real.configs.real import PointCloudFilter, TablePlaneConfig
from dexmani_real.geometry.camera import NATIVE_RGBD, CameraSnapshot, depth_rays
from dexmani_real.observations.point_cloud import filter_depth
from dexmani_real.utils.io import write_json


@dataclass(frozen=True)
class TablePlaneFit:
    plane_abcd: tuple[float, float, float, float]
    inlier_ratio: float
    rms_residual_m: float
    tilt_deg: float


def fit_table_plane(points_base: np.ndarray, config: TablePlaneConfig) -> TablePlaneFit:
    points = np.asarray(points_base, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_base must have shape [N,3]")
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < config.min_inlier_points:
        raise ValueError("not enough finite points for table calibration")

    rng = np.random.default_rng(config.seed)
    if len(points) > config.max_evaluated_points:
        points = points[rng.choice(len(points), size=config.max_evaluated_points, replace=False)]

    inlier = _ransac_inliers(points, rng, config)
    for _ in range(config.refinement_steps):
        normal, offset = _least_squares_plane(points[inlier])
        residual = np.abs(points @ normal + offset)
        inlier = residual <= config.inlier_distance_m
        inlier_count = int(np.count_nonzero(inlier))
        if inlier_count < config.min_inlier_points:
            raise ValueError("refined table plane lost required support")
    inlier_ratio = inlier_count / len(points)
    if inlier_ratio < config.min_inlier_ratio:
        raise ValueError("final table plane has insufficient support")
    tilt_deg = float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))
    if tilt_deg > config.max_tilt_deg:
        raise ValueError("refined table plane exceeds maximum tilt")
    return TablePlaneFit(
        plane_abcd=(float(normal[0]), float(normal[1]), float(normal[2]), offset),
        inlier_ratio=inlier_ratio,
        rms_residual_m=float(np.sqrt(np.mean(np.square(residual[inlier])))),
        tilt_deg=tilt_deg,
    )


def _least_squares_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    center = np.mean(points, axis=0, dtype=np.float64)
    centered = points - center
    covariance = centered.T @ centered / len(points)
    _, eigenvectors = np.linalg.eigh(covariance)
    normal = eigenvectors[:, 0]
    if normal[2] < 0:
        normal = -normal
    return normal, -float(normal @ center)


def _ransac_inliers(points: np.ndarray, rng: np.random.Generator, config: TablePlaneConfig) -> np.ndarray:
    # 每组独立无放回抽样，保留固定种子的候选顺序。批量求法向，逐平面打分以限制内存。
    triples = [rng.choice(len(points), 3, replace=False) for _ in range(config.ransac_trials)]
    a, b, c = points[triples].transpose(1, 0, 2)
    min_normal_z = np.cos(np.deg2rad(config.max_tilt_deg))
    best_mask: np.ndarray | None = None
    best_score = (0, -np.inf)
    for origin, normal in zip(a, np.cross(b - a, c - a), strict=True):
        norm = np.linalg.norm(normal)
        if norm <= 1e-12 or abs(normal[2]) / norm < min_normal_z:
            continue
        normal /= norm
        residual = np.abs(points @ normal - normal @ origin)
        inlier = residual <= config.inlier_distance_m
        count = int(np.count_nonzero(inlier))
        # 优先内点数，平局时选择平均误差较小的模型。
        if count >= max(config.min_inlier_points, best_score[0]):
            score = count, -float(np.mean(residual[inlier]))
            if score > best_score:
                best_score, best_mask = score, inlier

    if best_mask is None:
        raise ValueError("no table plane met the minimum inlier count")
    if best_score[0] / len(points) < config.min_inlier_ratio:
        raise ValueError("dominant horizontal plane has insufficient support")
    return best_mask


def fit_table_from_depth(
    depth_frames: Iterable[np.ndarray],
    camera: CameraSnapshot,
    xy_bounds: np.ndarray,
    filters: PointCloudFilter,
    config: TablePlaneConfig,
) -> TablePlaneFit:
    depth = camera.require_depth()
    transform = camera.T_xarm_base_from_depth
    rays = depth_rays(depth.intrinsics)
    lower_xy, upper_xy = xy_bounds
    point_batches: list[np.ndarray] = []
    for depth_raw in depth_frames:
        depth_m = depth.meters(depth_raw)
        valid = filter_depth(depth_m, filters)
        points = (rays[valid] * depth_m[valid, None]) @ transform[:3, :3].T + transform[:3, 3]
        # Z 边界会单侧截断桌面噪声并偏移拟合高度。
        xy = points[:, :2]
        points = points[np.all((xy >= lower_xy) & (xy <= upper_xy), axis=1)]
        if len(points) > config.max_points_per_frame:
            indices = np.linspace(0, len(points) - 1, config.max_points_per_frame, dtype=np.intp)
            points = points[indices]
        point_batches.append(points)
    return fit_table_plane(np.concatenate(point_batches), config)


def calibrate_table(runtime, camera_calibration):
    from dexmani_real.geometry.calibration import load_camera_transforms, resolve_table_plane_path

    config = runtime.calibration.table_plane
    # 只按 XY 裁剪，场景点云的 Z 范围可能不含桌面。
    xy_bounds = np.reshape(runtime.pointcloud.workspace, (2, 3))[:, :2]
    path = resolve_table_plane_path(runtime.environment.table_plane_path)
    extrinsics = load_camera_transforms(camera_calibration, serial=runtime.camera.serial)

    input("请清空桌面，按 Enter 采集深度。")
    with RealSenseCamera(runtime.camera, prioritize_fps=False).stream() as camera:
        serial = camera.active_serial
        snapshot = camera.snapshot(extrinsics(serial))
        frames: dict[int, np.ndarray] = {}
        while len(frames) < config.capture_frames:
            frame = camera.wait_for_frame()
            frames.setdefault(frame["depth_frame_number"], frame["depth"])

    fit = fit_table_from_depth(frames.values(), snapshot, xy_bounds, runtime.pointcloud.filter, config)
    a, b, c, d = fit.plane_abcd
    print(f"相机 {serial}  ·  {a:.6f}x {b:+.6f}y {c:+.6f}z {d:+.6f} = 0")
    print(f"内点 {fit.inlier_ratio:.1%}，均方根残差 {fit.rms_residual_m * 1000:.2f} mm，倾角 {fit.tilt_deg:.2f}°")
    print("保存会更新场景点云去桌面使用的标定。")
    if input(f"写入 {path}？[y/N] ").strip().lower() not in {"y", "yes"}:
        return
    assert snapshot.T_xarm_base_from_color is not None
    depth = snapshot.require_depth()
    stats = asdict(fit)
    write_json(
        {
            **dict(zip("abcd", stats.pop("plane_abcd"), strict=True)),
            "fit": stats,
            "settings": asdict(config),
            "depth_filter": asdict(runtime.pointcloud.filter),
            "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
            "camera_serial": snapshot.serial,
            "depth_geometry": NATIVE_RGBD,
            "depth_intrinsics": asdict(depth.intrinsics),
            "depth_scale_m": depth.scale_m,
            "T_color_from_depth": depth.T_color_from_depth.tolist(),
            "T_base_from_camera": snapshot.T_xarm_base_from_color.tolist(),
            "xy_bounds_m": xy_bounds.tolist(),
        },
        path,
    )
    print("桌面标定已保存。")
