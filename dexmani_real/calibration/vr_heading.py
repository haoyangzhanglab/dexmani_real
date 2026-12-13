"""VR 朝向估计、统计与基座对齐。"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.utils.io import write_json

MIN_HEADING_SAMPLES = 30
MIN_FORWARD_NORM = 1e-6
# 手移 20 cm、默认增益 0.7 时，2° 对应约 4.9 mm 横向偏差。
MAX_HEADING_STD_DEG = 2.0


@dataclass(frozen=True)
class HeadingCalibration:
    theta_deg: float
    std_deg: float
    max_deviation_deg: float
    frames: int


def estimate_heading(forwards: np.ndarray) -> HeadingCalibration:
    directions = forwards[:, :2]
    norms = np.linalg.norm(directions, axis=1)
    valid = np.isfinite(directions).all(axis=1) & (norms >= MIN_FORWARD_NORM)
    directions = directions[valid] / norms[valid, None]
    if len(directions) < MIN_HEADING_SAMPLES:
        raise ValueError("not enough horizontal VR heading samples")
    mean = directions.mean(axis=0)
    if np.linalg.norm(mean) < MIN_FORWARD_NORM:
        raise ValueError("VR samples have no stable mean heading")

    angles = np.arctan2(directions[:, 1], directions[:, 0])
    center = np.arctan2(mean[1], mean[0])
    delta = np.angle(np.exp(1j * (angles - center)))
    inliers = np.abs(delta) <= max(1e-12, 3 * np.sqrt(np.mean(delta**2)))
    if np.count_nonzero(inliers) < MIN_HEADING_SAMPLES:
        raise ValueError("not enough VR heading inliers")
    mean = directions[inliers].mean(axis=0)
    if np.linalg.norm(mean) < MIN_FORWARD_NORM:
        raise ValueError("VR inliers have no stable mean heading")
    theta = np.arctan2(mean[1], mean[0])
    deviation = np.rad2deg(np.angle(np.exp(1j * (angles[inliers] - theta))))
    return HeadingCalibration(
        float(np.rad2deg(theta)),
        float(deviation.std()),
        float(np.abs(deviation).max()),
        int(inliers.sum()),
    )


def load_vr_transform(path: str | Path) -> np.ndarray:
    """从有限朝向角构造机器人基座对齐旋转。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    theta_deg = float(payload["theta_deg"])
    if not np.isfinite(theta_deg):
        raise ValueError("VR heading must be finite")
    # R_z(-theta) 将 VR FLU 前向映射到机器人基座 +X。
    theta = np.deg2rad(theta_deg)
    cosine, sine = np.cos(theta), np.sin(theta)
    return np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]])


def save_vr_transform(calibration: HeadingCalibration, path: str | Path = VR_TRANSFORM_PATH) -> Path:
    if not 0 <= calibration.std_deg <= MAX_HEADING_STD_DEG:
        raise ValueError(
            f"VR heading spread σ={calibration.std_deg:.2f}° (limit {MAX_HEADING_STD_DEG:g}°). "
            "Calibration unchanged. Hold still and retry."
        )
    return write_json({"theta_deg": calibration.theta_deg}, path)
