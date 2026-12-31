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
        self.config = config
        self.intrinsics = intrinsics.matrix()
        self.distortion = intrinsics.opencv_distortion()

        # IPPE_SQUARE 要求左上、右上、右下、左下的标记局部坐标。
        half_m = self.config.marker_size_m / 2
        self.corners: np.ndarray = np.array([
            [-half_m, half_m, 0],
            [half_m, half_m, 0],
            [half_m, -half_m, 0],
            [-half_m, -half_m, 0],
        ], dtype=np.float32)

        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), parameters)

    def detect(self, bgr: np.ndarray) -> tuple[np.ndarray | None, tuple[np.ndarray, np.ndarray] | None]:
        corners, ids, _ = self.detector.detectMarkers(bgr)
        if ids is not None:
            for corner, marker_id in zip(corners, ids.ravel(), strict=True):
                if marker_id == self.config.marker_id:
                    corner = corner.reshape(4, 2)
                    return corner, self._estimate_pose(corner)
        return None, None

    def _estimate_pose(self, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        ok, rvec, tvec = cv2.solvePnP(
            self.corners, corners, self.intrinsics, self.distortion,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            return None

        corners_camera = self.corners @ cv2.Rodrigues(rvec)[0].T + tvec.ravel()
        if np.any(corners_camera[:, 2] <= 0):
            return None

        projected = cv2.projectPoints(self.corners, rvec, tvec, self.intrinsics, self.distortion)[0]
        residual_px = projected.reshape(4, 2) - corners
        rms_px = np.sqrt(np.mean(np.sum(residual_px**2, axis=1)))
        return (rvec.ravel(), tvec.ravel()) if rms_px <= self.config.max_reprojection_rms_px else None

    def average_marker_pose(self, poses: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        reject_if(len(poses) < self.config.min_detected_frames, "too few valid marker frames", SampleRejected)
        rotation_vectors, translations = (np.stack(vectors) for vectors in zip(*poses, strict=True))
        rotations = Rotation.from_rotvec(rotation_vectors)

        # 先检查一致性再平均，避免平面双解或异常帧污染整组姿态。
        first, second = np.triu_indices(len(translations), k=1)
        spread_m: np.floating = np.max(np.linalg.norm(translations[first] - translations[second], axis=1))
        spread_deg = np.rad2deg((rotations[first].inv() * rotations[second]).magnitude()).max()
        if spread_m > self.config.max_position_spread_m or spread_deg > self.config.max_rotation_spread_deg:
            raise SampleRejected(f"inconsistent marker poses: {spread_m * 1000:.3f} mm / {spread_deg:.3f} deg")

        camera_from_marker = np.eye(4)
        camera_from_marker[:3, :3] = rotations.mean().as_matrix()
        camera_from_marker[:3, 3] = np.median(translations, axis=0)
        return camera_from_marker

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
    reject_if(
        len(eef_poses) < config.min_samples,
        f"need at least {config.min_samples} samples, have {len(eef_poses)}",
    )
    check_excitation(eef_poses[:, :3, :3], config)

    # 固定相机、标记随末端运动，OpenCV 的第一组输入需用 T_eef_from_base。
    eef_from_base = np.linalg.inv(eef_poses)
    gripper = list(eef_from_base[:, :3, :3]), list(eef_from_base[:, :3, 3])
    marker = list(marker_poses[:, :3, :3]), list(marker_poses[:, :3, 3])

    candidates = []
    for name in ("TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"):
        method = getattr(cv2, f"CALIB_HAND_EYE_{name}")
        try:
            rotation, translation = cv2.calibrateHandEye(*gripper, *marker, method=method)
            base_from_camera = np.eye(4)
            base_from_camera[:3, :3] = rotation
            base_from_camera[:3, 3] = translation.ravel()
            base_from_camera = validate_rigid_transform(base_from_camera, label=f"{name} hand-eye result")

            errors_mm, errors_deg = closed_loop_errors(base_from_camera, eef_from_base, marker_poses)
            rms_mm = float(np.sqrt(np.mean(errors_mm**2)))
            rms_deg = float(np.sqrt(np.mean(errors_deg**2)))
            require(np.isfinite((rms_mm, rms_deg)).all(), "nonfinite hand-eye residuals")
        except (cv2.error, ValueError) as exc:
            logger.warning("%s: %s", name, exc)
            continue

        # 用各自的验收阈值归一化，才能跨单位定位最差样本。
        normalized_errors = np.maximum(
            errors_mm / config.max_position_rms_mm,
            errors_deg / config.max_rotation_rms_deg,
        )
        quality_ok = rms_mm <= config.max_position_rms_mm and rms_deg <= config.max_rotation_rms_deg
        candidates.append(HandEyeResult(
            T_base_from_camera=base_from_camera,
            method=name,
            position_rms_mm=rms_mm,
            rotation_rms_deg=rms_deg,
            worst_sample=int(np.argmax(normalized_errors)),
            quality_ok=quality_ok,
        ))

    require(candidates, "no hand-eye candidate produced a valid transform and residuals")
    return min(
        candidates,
        key=lambda result: (not result.quality_ok, result.position_rms_mm, result.rotation_rms_deg),
    )

def check_excitation(rotations: np.ndarray, config: HandEyeConfig) -> None:
    first, second = np.triu_indices(len(rotations), k=1)
    rotvecs = Rotation.from_matrix(rotations[second] @ rotations[first].transpose(0, 2, 1)).as_rotvec()
    angles_rad = np.linalg.norm(rotvecs, axis=1)
    valid = np.rad2deg(angles_rad) >= config.min_rotation_deg
    axes = rotvecs[valid] / angles_rad[valid, None]

    # 同轴正反旋转无法提供独立约束。
    cosines = np.abs(axes @ axes.T)
    np.fill_diagonal(cosines, np.inf)
    threshold = np.cos(np.deg2rad(config.min_axis_separation_deg))
    require((cosines <= threshold).any(), "insufficient rotation axes")

def closed_loop_errors(transform, eef_from_base, marker_poses):
    # 标记固定在末端，外参正确时它在末端系中的位姿应恒定。
    eef_from_marker = eef_from_base @ transform @ marker_poses
    positions_m = eef_from_marker[:, :3, 3]
    errors_mm = np.linalg.norm(positions_m - positions_m.mean(axis=0), axis=1) * 1000

    rotations = Rotation.from_matrix(eef_from_marker[:, :3, :3])
    errors_deg = np.rad2deg((rotations.mean().inv() * rotations).magnitude())
    return errors_mm, errors_deg
