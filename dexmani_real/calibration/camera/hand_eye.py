"""Eye-to-hand 求解与刚性标记的闭环残差。"""

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.configs.perception.calibration import HandEyeConfig
from dexmani_real.geometry.pose import validate_rigid_transform

HAND_EYE_METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HandEyeResult:
    """外参、闭环 RMS 以及最差样本在输入中的下标。"""

    T_base_from_camera: np.ndarray
    method: str
    position_rms_mm: float
    rotation_rms_deg: float
    worst_sample: int
    quality_ok: bool


def solve_hand_eye(eef_poses: np.ndarray, marker_poses: np.ndarray, config: HandEyeConfig) -> HandEyeResult:
    """由 T_base_from_eef、T_camera_from_marker 求外参，比较五种候选算法。"""
    if len(eef_poses) < config.min_samples:
        raise ValueError(f"need at least {config.min_samples} samples, have {len(eef_poses)}")
    return _fit(_eef_from_base(eef_poses), marker_poses, config)


def _eef_from_base(eef_poses: np.ndarray) -> np.ndarray:
    # Eye-to-hand 需要颠倒机械臂位姿的方向，OpenCV 才会返回 T_base_from_camera。
    inverse = np.broadcast_to(np.eye(4), eef_poses.shape).copy()
    inverse[:, :3, :3] = eef_poses[:, :3, :3].transpose(0, 2, 1)
    inverse[:, :3, 3] = -np.einsum("nij,nj->ni", inverse[:, :3, :3], eef_poses[:, :3, 3])
    return inverse


def _fit(eef_from_base: np.ndarray, marker_poses: np.ndarray, config: HandEyeConfig) -> HandEyeResult:
    check_excitation(eef_from_base[:, :3, :3].transpose(0, 2, 1), config)
    inputs = (
        list(eef_from_base[:, :3, :3]),
        list(eef_from_base[:, :3, 3]),
        list(marker_poses[:, :3, :3]),
        list(marker_poses[:, :3, 3]),
    )
    candidates = []
    for name, method in HAND_EYE_METHODS.items():
        try:
            rotation, translation = cv2.calibrateHandEye(*inputs, method=method)
            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = translation.ravel()
            transform = validate_rigid_transform(transform, label=f"{name} hand-eye result")
            mm, deg = closed_loop_errors(transform, eef_from_base, marker_poses)
            rms_mm = float(np.sqrt(np.mean(mm**2)))
            rms_deg = float(np.sqrt(np.mean(deg**2)))
            if not np.isfinite((rms_mm, rms_deg)).all():
                raise ValueError("nonfinite hand-eye residuals")
        except (cv2.error, ValueError) as exc:
            logger.warning("%s: %s", name, exc)
            continue
        # 按各自门限归一化，位置与旋转异常均可定位。
        errors = np.maximum(mm / config.max_position_rms_mm, deg / config.max_rotation_rms_deg)
        quality_ok = rms_mm <= config.max_position_rms_mm and rms_deg <= config.max_rotation_rms_deg
        candidates.append(HandEyeResult(transform, name, rms_mm, rms_deg, int(np.argmax(errors)), quality_ok))
    if not candidates:
        raise ValueError("no hand-eye candidate produced a valid transform and residuals")
    return min(candidates, key=lambda result: (not result.quality_ok, result.position_rms_mm, result.rotation_rms_deg))


def check_excitation(rotations: np.ndarray, config: HandEyeConfig) -> None:
    first, second = np.triu_indices(len(rotations), k=1)
    relative = rotations[second] @ rotations[first].transpose(0, 2, 1)
    vectors = Rotation.from_matrix(relative).as_rotvec()
    angles = np.linalg.norm(vectors, axis=1)
    valid = np.rad2deg(angles) >= config.min_rotation_deg
    axes = vectors[valid] / angles[valid, None]
    threshold = np.cos(np.deg2rad(config.min_axis_separation_deg))
    # 旋转轴正反等价；任意两条相隔足够角度的轴即可。
    for index, axis in enumerate(axes[:-1]):
        if np.any(np.abs(axes[index + 1 :] @ axis) <= threshold):
            return
    raise ValueError("insufficient hand-eye excitation; add rotation about another direction")


def closed_loop_errors(
    transform: np.ndarray, eef_from_base: np.ndarray, marker_poses: np.ndarray, *, reference=slice(None)
) -> tuple[np.ndarray, np.ndarray]:
    marker_in_eef = eef_from_base @ transform @ marker_poses
    positions = marker_in_eef[:, :3, 3]
    position_errors = np.linalg.norm(positions - positions[reference].mean(axis=0), axis=1) * 1000
    rotations = Rotation.from_matrix(marker_in_eef[:, :3, :3])
    rotation_errors = np.rad2deg((rotations[reference].mean().inv() * rotations).magnitude())
    return position_errors, rotation_errors


def leave_one_out_errors(
    eef_poses: np.ndarray, marker_poses: np.ndarray, *, full: HandEyeResult, config: HandEyeConfig, check_abort=None
) -> list[dict]:
    """每次用其余姿态重新选解，留出姿态也不参与标记安装位姿的估计。"""
    baseline = full.T_base_from_camera
    results: list[dict] = []
    inverse = _eef_from_base(eef_poses)
    indices = np.arange(len(eef_poses))
    for i in range(len(eef_poses)):
        if check_abort is not None:
            check_abort()
        train = indices != i
        try:
            fit = _fit(inverse[train], marker_poses[train], config)
        except ValueError as exc:
            results.append({"index": i, "status": "failed", "error": str(exc)})
            continue
        transform = fit.T_base_from_camera
        mm, deg = closed_loop_errors(transform, inverse, marker_poses, reference=train)
        drift = Rotation.from_matrix(baseline[:3, :3].T @ transform[:3, :3]).magnitude()
        results.append(
            {
                "index": i,
                "status": "ok",
                "position_mm": float(mm[i]),
                "rotation_deg": float(deg[i]),
                "method": fit.method,
                "quality_ok": fit.quality_ok,
                "translation_drift_mm": float(np.linalg.norm(transform[:3, 3] - baseline[:3, 3]) * 1000),
                "rotation_drift_deg": float(np.rad2deg(drift)),
            }
        )
    return results
