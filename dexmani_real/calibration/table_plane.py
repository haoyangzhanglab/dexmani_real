from dataclasses import dataclass
import numpy as np
from dexmani_real.configs.real import TablePlaneConfig
from dexmani_real.geometry.depth import filter_depth
from dexmani_real.geometry.pose import transform_points
from dexmani_real.geometry.projection import depth_rays, unproject_depth
from dexmani_real.utils import reject_if, require

def require_calibration() -> type:
    """采集前检查标定依赖，使用已有标定时无需加载 scikit-learn。"""
    try:
        from sklearn.linear_model import RANSACRegressor
    except ImportError as exc:
        raise RuntimeError("桌面标定需要 scikit-learn，请安装 dexmani_real[calibration]") from exc
    return RANSACRegressor

@dataclass(frozen=True)
class TablePlaneFit:
    plane_abcd: tuple[float, float, float, float]
    inlier_ratio: float
    rms_residual_m: float
    tilt_deg: float
    xy_std_m: float

def _xy_std_m(xy: np.ndarray) -> float:
    """沿 XY 短主轴的标准差。等比例重复采样不增加覆盖范围。"""
    singular_values = np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)
    return float(singular_values[-1] / np.sqrt(len(xy)))

def fit_table_plane(points_base: np.ndarray, config: TablePlaneConfig) -> TablePlaneFit:
    points = np.asarray(points_base, dtype=np.float64)
    require(points.ndim == 2 and points.shape[1] == 3, "points_base must have shape [N,3]")
    points = points[np.all(np.isfinite(points), axis=1)]
    reject_if(len(points) < config.min_inlier_points, "not enough finite points for table calibration")

    if len(points) > config.max_evaluated_points:
        rng = np.random.default_rng(config.seed)
        points = points[rng.choice(len(points), size=config.max_evaluated_points, replace=False)]

    # z = ax + by + c。先检查三点的平面覆盖范围，再按倾角筛选候选模型。
    max_slope = np.tan(np.deg2rad(config.max_tilt_deg))

    def valid_plane(model, _xy, _z):
        return np.linalg.norm(model.coef_) <= max_slope and np.isfinite(model.intercept_)

    RANSACRegressor = require_calibration()
    regressor = RANSACRegressor(
        min_samples=3,
        residual_threshold=config.inlier_distance_m,
        max_trials=config.ransac_trials,
        is_data_valid=lambda xy, z: _xy_std_m(xy) >= config.min_xy_std_m,
        is_model_valid=valid_plane,
        random_state=config.seed,
    )
    xy, z = points[:, :2], points[:, 2]
    model = regressor.fit(xy, z).estimator_

    # scikit-learn 最后用全部内点重拟合，不会再次调用 is_model_valid。
    require(valid_plane(model, xy, z), "degenerate or excessively tilted table plane")
    a, b = model.coef_
    plane = np.array([-a, -b, 1.0, -model.intercept_])
    plane /= np.linalg.norm(plane[:3])

    # 去桌面按向上的单位法向测距，验收也用相同的正交距离。
    residual_m = np.abs(points @ plane[:3] + plane[3])
    inliers = residual_m <= config.inlier_distance_m
    inlier_count = int(np.count_nonzero(inliers))
    reject_if(inlier_count < config.min_inlier_points, "final table plane has too few inliers")
    inlier_ratio = inlier_count / len(points)
    reject_if(inlier_ratio < config.min_inlier_ratio, "final table plane has insufficient support")

    xy_std_m = _xy_std_m(xy[inliers])
    require(
        xy_std_m >= config.min_xy_std_m,
        f"table inlier XY spread {xy_std_m:.4f} m below {config.min_xy_std_m} m",
    )
    return TablePlaneFit(
        plane_abcd=tuple(plane.tolist()),
        inlier_ratio=inlier_ratio,
        rms_residual_m=float(np.sqrt(np.mean(residual_m[inliers]**2))),
        tilt_deg=float(np.degrees(np.arccos(plane[2]))),
        xy_std_m=xy_std_m,
    )

def fit_table_from_depth(depth_frames, camera, xy_bounds, filters, config):
    base_from_depth = camera.T_xarm_base_from_depth
    calibration = camera.require_depth()
    rays = depth_rays(calibration.intrinsics)
    lower_xy, upper_xy = xy_bounds

    point_batches: list[np.ndarray] = []
    for depth_raw in depth_frames:
        depth_m = calibration.meters(depth_raw)
        pixels = np.flatnonzero(filter_depth(depth_m, filters))
        points_base = transform_points(unproject_depth(rays, depth_m, pixels), base_from_depth)

        # Z 边界会单侧截断桌面噪声并偏移拟合高度。
        xy = points_base[:, :2]
        points_base = points_base[np.all((xy >= lower_xy) & (xy <= upper_xy), axis=1)]
        if len(points_base) > config.max_points_per_frame:
            indices = np.linspace(0, len(points_base) - 1, config.max_points_per_frame, dtype=np.intp)
            points_base = points_base[indices]
        point_batches.append(points_base)

    return fit_table_plane(np.concatenate(point_batches), config)
