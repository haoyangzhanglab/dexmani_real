from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.configs.real import HandEyeConfig
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.utils import logger, reject_if, require

ARUCO_DICT, ARUCO_DICT_NAME = cv2.aruco.DICT_7X7_50, "7x7_50"


class SampleRejected(ValueError):
    """观测不满足采样条件，可重新摆位后重试。"""


class ArucoSampler:
    def __init__(self, intrinsics, config: HandEyeConfig):
        self.config, self.intrinsics = config, intrinsics.matrix()
        self.distortion = np.asarray(intrinsics.distortion_coeffs) if intrinsics.has_distortion else np.zeros(5)
        half = self.config.marker_size_m / 2
        # IPPE_SQUARE 要求左上、右上、右下、左下的标记局部坐标。
        self.corners: np.ndarray = np.array(
            [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float32
        )
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), parameters)

    def detect(self, rgb: np.ndarray) -> tuple[np.ndarray | None, tuple[np.ndarray, np.ndarray] | None]:
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if ids is not None:
            for corner, marker_id in zip(corners, ids.ravel(), strict=True):
                if marker_id == self.config.marker_id:
                    corner = corner.reshape(4, 2)
                    return corner, self._estimate_pose(corner)
        return None, None

    def _estimate_pose(self, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        ok, rvec, tvec = cv2.solvePnP(
            self.corners, corners, self.intrinsics, self.distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            return None
        rotation = cv2.Rodrigues(rvec)[0]
        if np.any((self.corners @ rotation.T + tvec.ravel())[:, 2] <= 0):
            return None
        projected = cv2.projectPoints(self.corners, rvec, tvec, self.intrinsics, self.distortion)[0]
        rms = np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - corners) ** 2, axis=1)))
        if not np.isfinite(rms) or rms > self.config.max_reprojection_rms_px:
            return None
        return rvec.ravel(), tvec.ravel()

    def average_marker_pose(self, poses: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        reject_if(len(poses) < self.config.min_detected_frames, "too few valid marker frames", SampleRejected)
        rotation_vectors, translations = (np.stack(vectors) for vectors in zip(*poses, strict=True))
        rotations = Rotation.from_rotvec(rotation_vectors)
        first, second = np.triu_indices(len(translations), k=1)
        position_spread: np.floating = np.max(np.linalg.norm(translations[first] - translations[second], axis=1))
        rotation_spread = np.rad2deg((rotations[first].inv() * rotations[second]).magnitude()).max()
        # 先检查一致性再平均，避免平面双解或异常帧污染整组姿态。
        if position_spread > self.config.max_position_spread_m or rotation_spread > self.config.max_rotation_spread_deg:
            raise SampleRejected(
                f"inconsistent marker poses: {position_spread * 1000:.3f} mm / {rotation_spread:.3f} deg"
            )
        transform = np.eye(4)
        transform[:3, :3] = rotations.mean().as_matrix()
        transform[:3, 3] = np.median(translations, axis=0)
        return transform


@dataclass(frozen=True)
class HandEyeResult:
    T_base_from_camera: np.ndarray
    method: str
    position_rms_mm: float
    rotation_rms_deg: float
    worst_sample: int
    quality_ok: bool


def solve_hand_eye(eef_poses: np.ndarray, marker_poses: np.ndarray, config: HandEyeConfig) -> HandEyeResult:
    """由 T_base_from_eef、T_camera_from_marker 求外参，比较五种候选算法。"""
    reject_if(len(eef_poses) < config.min_samples, f"need at least {config.min_samples} samples, have {len(eef_poses)}")
    check_excitation(eef_poses[:, :3, :3], config)
    # Eye-to-hand 的输入方向是 T_eef_from_base。
    eef_from_base = np.linalg.inv(eef_poses)
    inputs = [list(poses[:, :3, part]) for poses in (eef_from_base, marker_poses) for part in (slice(3), 3)]
    candidates = []
    for name in ("TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"):
        method = getattr(cv2, f"CALIB_HAND_EYE_{name}")
        try:
            rotation, translation = cv2.calibrateHandEye(inputs[0], inputs[1], inputs[2], inputs[3], method=method)
            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = translation.ravel()
            transform = validate_rigid_transform(transform, label=f"{name} hand-eye result")
            mm, deg = closed_loop_errors(transform, eef_from_base, marker_poses)
            rms_mm, rms_deg = float(np.sqrt(np.mean(mm**2))), float(np.sqrt(np.mean(deg**2)))
            require(np.isfinite((rms_mm, rms_deg)).all(), "nonfinite hand-eye residuals")
        except (cv2.error, ValueError) as exc:
            logger.warning("%s: %s", name, exc)
            continue
        # 按各自门限归一化，位置与旋转异常均可定位。
        errors = np.maximum(mm / config.max_position_rms_mm, deg / config.max_rotation_rms_deg)
        quality_ok = rms_mm <= config.max_position_rms_mm and rms_deg <= config.max_rotation_rms_deg
        candidates.append(HandEyeResult(transform, name, rms_mm, rms_deg, int(np.argmax(errors)), quality_ok))
    require(candidates, "no hand-eye candidate produced a valid transform and residuals")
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
    require((np.abs(axes @ axes.T)[np.triu_indices(len(axes), 1)] <= threshold).any(), "insufficient rotation axes")


def closed_loop_errors(transform, eef_from_base, marker_poses):
    marker_in_eef = eef_from_base @ transform @ marker_poses
    positions = marker_in_eef[:, :3, 3]
    position_errors = np.linalg.norm(positions - positions.mean(axis=0), axis=1) * 1000
    rotations = Rotation.from_matrix(marker_in_eef[:, :3, :3])
    rotation_errors = np.rad2deg((rotations.mean().inv() * rotations).magnitude())
    return position_errors, rotation_errors
