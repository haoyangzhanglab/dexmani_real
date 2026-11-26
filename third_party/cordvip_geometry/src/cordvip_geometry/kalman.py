"""上游 6D Kalman 的时间戳、角度连续性和候选提交适配。"""

from functools import cache
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType

import numpy as np
from scipy.spatial.transform import Rotation


def pose_vector(pose, reference_angles=None):
    """选择靠近预测值的等价 XYZ Euler 表示，包括 pitch 的奇异位置。"""
    rotation = pose[:3, :3]
    cos_pitch = np.hypot(rotation[0, 0], rotation[1, 0])
    pitch = np.arctan2(-rotation[2, 0], cos_pitch)
    if cos_pitch > 1e-8:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        # 此时只能观测 roll - sign(pitch) * yaw，沿用预测的 yaw。
        yaw = 0.0 if reference_angles is None else reference_angles[2]
        roll = np.arctan2(-rotation[1, 2], rotation[1, 1]) + np.sign(pitch) * yaw
    angles = np.array([roll, pitch, yaw])
    if reference_angles is not None:
        candidates = np.stack((angles, [roll + np.pi, np.pi - pitch, yaw + np.pi]))
        residuals = (candidates - reference_angles + np.pi) % (2 * np.pi) - np.pi
        angles = (
            reference_angles + residuals[np.argmin(np.linalg.norm(residuals, axis=1))]
        )
    return np.r_[pose[:3, 3], angles]


@cache
def _load_kalman_class(path):
    module = ModuleType("foundationpose_plus_plus_kalman")
    SourceFileLoader(module.__name__, str(path)).exec_module(module)
    return module.KalmanFilter6D


class KalmanPose:
    def __init__(self, root, pose, timestamp_ns, noise_scale):
        path = Path(root) / "src/utils/kalman_filter_6d.py"
        self.filter = _load_kalman_class(path)(noise_scale)
        self.mean, self.covariance = self.filter.initiate(pose_vector(pose))
        self.timestamp_ns = timestamp_ns

    def predict(self, timestamp_ns, xy=None):
        dt = (timestamp_ns - self.timestamp_ns) / 1e9
        mean, covariance = self.filter.predict(self.mean, self.covariance, dt)
        if xy is not None:
            mean, covariance = self.filter.update_from_xy(mean, covariance, xy)
        pose = np.eye(4)
        pose[:3, 3] = mean[:3]
        pose[:3, :3] = Rotation.from_euler("xyz", mean[3:6]).as_matrix()
        return pose, (mean, covariance)

    def accept(self, pose, timestamp_ns, predicted):
        mean, covariance = predicted
        measurement = pose_vector(pose, mean[3:6])
        self.mean, self.covariance = self.filter.update(mean, covariance, measurement)
        self.timestamp_ns = timestamp_ns
