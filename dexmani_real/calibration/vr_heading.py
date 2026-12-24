import numpy as np

from dexmani_real.configs.real import VRHeadingConfig
from dexmani_real.utils import reject_if, require

# 接近竖直时水平投影退化，方向角没有定义。
MIN_FORWARD_NORM = 1e-6


def _mean_heading(directions: np.ndarray, config: VRHeadingConfig) -> float:
    reject_if(len(directions) < config.min_samples, f"VR heading requires at least {config.min_samples} valid samples")
    mean = directions.mean(axis=0)
    reject_if(np.linalg.norm(mean) < MIN_FORWARD_NORM, "VR samples have no stable mean heading")
    return np.arctan2(mean[1], mean[0])


def estimate_heading(forwards: np.ndarray, stamps: np.ndarray, config: VRHeadingConfig):
    """水平朝向、角度标准差及最终内点的接收时间。角度单位为度。"""
    directions = forwards[:, :2]
    norms = np.linalg.norm(directions, axis=1)
    valid = np.isfinite(norms) & (norms >= MIN_FORWARD_NORM)
    directions = directions[valid] / norms[valid, None]
    center = _mean_heading(directions, config)
    angles = np.arctan2(directions[:, 1], directions[:, 0])
    # 用最短角差筛除离群帧，避免把跨越 ±π 的样本分到两侧。
    delta = np.angle(np.exp(1j * (angles - center)))
    inliers = np.abs(delta) <= max(1e-12, config.outlier_sigma * np.sqrt(np.mean(delta**2)))
    theta = _mean_heading(directions[inliers], config)
    deviation = np.rad2deg(np.angle(np.exp(1j * (angles[inliers] - theta))))
    std = float(deviation.std())
    require(0 <= std <= config.max_std_deg, f"VR heading spread {std:.2f}° too high")
    used = stamps[valid][inliers]
    require(np.ptp(used) > 0, "VR heading inliers have zero receive span. Calibration unchanged.")
    return float(np.rad2deg(theta)), std, used
