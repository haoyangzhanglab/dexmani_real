import numpy as np
from dexmani_real.configs.real import VRHeadingConfig
from dexmani_real.utils import reject_if, require

MIN_FORWARD_NORM = 1e-6  # 接近竖直时水平投影退化，方向角没有定义。

def _mean_heading(directions: np.ndarray, min_samples: int) -> float:
    reject_if(len(directions) < min_samples, f"VR heading requires at least {min_samples} valid samples")
    mean = directions.mean(axis=0)
    reject_if(np.linalg.norm(mean) < MIN_FORWARD_NORM, "VR samples have no stable mean heading")
    return np.arctan2(mean[1], mean[0])

def estimate_heading(forwards: np.ndarray, stamps: np.ndarray, config: VRHeadingConfig):
    """返回水平朝向、角度标准差和内点数。角度单位为度。"""
    directions = forwards[:, :2]
    norms = np.linalg.norm(directions, axis=1)
    valid = np.isfinite(norms) & (norms >= MIN_FORWARD_NORM)
    directions = directions[valid] / norms[valid, None]

    # 用最短角差筛除离群帧，避免把跨越 ±π 的样本分到两侧。
    center_rad = _mean_heading(directions, config.min_samples)
    angles_rad = np.arctan2(directions[:, 1], directions[:, 0])
    delta_rad = np.angle(np.exp(1j * (angles_rad - center_rad)))
    inliers = np.abs(delta_rad) <= max(1e-12, config.outlier_sigma * np.sqrt(np.mean(delta_rad**2)))

    heading_rad = _mean_heading(directions[inliers], config.min_samples)
    deviation_deg = np.rad2deg(np.angle(np.exp(1j * (angles_rad[inliers] - heading_rad))))
    std_deg = float(deviation_deg.std())
    require(std_deg <= config.max_std_deg, f"VR heading spread {std_deg:.2f}° too high")

    inlier_stamps = stamps[valid][inliers]
    require(np.ptp(inlier_stamps) > 0, "VR heading inliers have zero receive span. Calibration unchanged.")
    return float(np.rad2deg(heading_rad)), std_deg, len(inlier_stamps)
