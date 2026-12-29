from dataclasses import dataclass
import numpy as np
from dexmani_real.configs.real import TablePlaneConfig
from dexmani_real.geometry.depth import filter_depth
from dexmani_real.geometry.projection import depth_rays
from dexmani_real.utils import reject_if, require, require_value

@dataclass(frozen=True)
class TablePlaneFit:
    plane_abcd: tuple[float, float, float, float]
    inlier_ratio: float
    rms_residual_m: float
    tilt_deg: float

def fit_table_plane(points_base: np.ndarray, config: TablePlaneConfig) -> TablePlaneFit:
    points = np.asarray(points_base, dtype=np.float64)
    require(points.ndim == 2 and points.shape[1] == 3, "points_base must have shape [N,3]")
    points = points[np.all(np.isfinite(points), axis=1)]
    reject_if(len(points) < config.min_inlier_points, "not enough finite points for table calibration")

    rng = np.random.default_rng(config.seed)
    if len(points) > config.max_evaluated_points:
        points = points[rng.choice(len(points), size=config.max_evaluated_points, replace=False)]

    inliers = _ransac_inliers(points, rng, config)
    for _ in range(config.refinement_steps):
        normal, offset_m = _least_squares_plane(points[inliers])
        residual_m = np.abs(points @ normal + offset_m)
        inliers = residual_m <= config.inlier_distance_m
        inlier_count = int(np.count_nonzero(inliers))
        reject_if(inlier_count < config.min_inlier_points, "refined table plane lost required support")

    inlier_ratio = inlier_count / len(points)
    reject_if(inlier_ratio < config.min_inlier_ratio, "final table plane has insufficient support")

    tilt_deg = float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))
    reject_if(tilt_deg > config.max_tilt_deg, "refined table plane exceeds maximum tilt")

    return TablePlaneFit(
        (*normal.tolist(), offset_m),
        inlier_ratio,
        float(np.sqrt(np.mean(residual_m[inliers]**2))),
        tilt_deg,
    )

def _least_squares_plane(points):
    # 最小方差方向给出法向，统一朝上才能按有符号距离去除桌面。
    normal = np.linalg.eigh(np.cov(points.T))[1][:, 0]
    normal = -normal if normal[2] < 0 else normal
    return normal, -float(normal @ points.mean(axis=0))

def _ransac_inliers(points: np.ndarray, rng: np.random.Generator, config: TablePlaneConfig) -> np.ndarray:
    # 组内无放回，组间独立，保留固定种子的候选顺序。
    triples = [rng.choice(len(points), 3, replace=False) for _ in range(config.ransac_trials)]
    a, b, c = points[triples].transpose(1, 0, 2)
    min_normal_z = np.cos(np.deg2rad(config.max_tilt_deg))

    # 每次只保留最佳内点掩码，候选平面可以共用残差缓冲。
    residual_m = np.empty(len(points), dtype=points.dtype)
    best_mask: np.ndarray | None = None
    best_score = (0, -np.inf)
    for origin, normal in zip(a, np.cross(b - a, c - a), strict=True):
        norm = np.linalg.norm(normal)
        if norm <= 1e-12 or abs(normal[2]) / norm < min_normal_z:
            continue

        normal /= norm
        np.matmul(points, normal, out=residual_m)
        residual_m -= normal @ origin
        np.abs(residual_m, out=residual_m)
        inliers = residual_m <= config.inlier_distance_m

        count = int(np.count_nonzero(inliers))
        if count >= max(config.min_inlier_points, best_score[0]):
            # 只在内点数相同时用平均残差决定优劣。
            score = count, -float(np.mean(residual_m[inliers]))
            if score > best_score:
                best_score, best_mask = score, inliers

    best_mask = require_value(best_mask, "no table plane met the minimum inlier count")
    reject_if(best_score[0] / len(points) < config.min_inlier_ratio, "weak table plane support")
    return best_mask

def fit_table_from_depth(depth_frames, camera, xy_bounds, filters, config):
    base_from_depth = camera.T_xarm_base_from_depth
    calibration = camera.depth
    rays = depth_rays(calibration.intrinsics)
    lower_xy, upper_xy = xy_bounds

    point_batches: list[np.ndarray] = []
    for depth_raw in depth_frames:
        depth_m = calibration.meters(depth_raw)
        valid = filter_depth(depth_m, filters)
        points_base = (
            (rays[valid] * depth_m[valid, None]) @ base_from_depth[:3, :3].T
            + base_from_depth[:3, 3]
        )

        # Z 边界会单侧截断桌面噪声并偏移拟合高度。
        xy = points_base[:, :2]
        points_base = points_base[np.all((xy >= lower_xy) & (xy <= upper_xy), axis=1)]
        if len(points_base) > config.max_points_per_frame:
            indices = np.linspace(0, len(points_base) - 1, config.max_points_per_frame, dtype=np.intp)
            points_base = points_base[indices]
        point_batches.append(points_base)

    return fit_table_plane(np.concatenate(point_batches), config)
