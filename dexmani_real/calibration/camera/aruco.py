"""ArUco 检测与静止机械臂上的多帧采样。"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.configs.perception.calibration import HandEyeConfig
from dexmani_real.utils.timing import sample_is_fresh

if TYPE_CHECKING:
    from dexmani_real.cameras.realsense import CameraFrame
    from dexmani_real.configs.devices.sensors import CameraConfig
    from dexmani_real.configs.devices.xarm7 import XArm7Config
    from dexmani_real.geometry.camera import CameraIntrinsics

ARUCO_DICT = cv2.aruco.DICT_7X7_50
ARUCO_DICT_NAME = "7x7_50"


class SampleRejected(ValueError):
    """观测不满足采样条件，可重新摆位后重试。"""


class ArucoSampler:
    def __init__(self, intrinsics: CameraIntrinsics, config: HandEyeConfig):
        self.config = config
        self.intrinsics = intrinsics.matrix()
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

    def capture(
        self,
        read_camera: Callable[[], CameraFrame | None],
        read_arm: Callable[[], np.void],
        *,
        camera_config: CameraConfig,
        arm_config: XArm7Config,
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回停稳时的关节位置与 T_camera_from_marker。"""

        def stationary_qpos(reference: np.ndarray | None = None) -> np.ndarray:
            arm = read_arm()
            if not arm_config.within_standstill_speed(arm["qvel"]):
                raise SampleRejected("arm is moving during calibration capture")
            qpos = arm["qpos"]
            if (
                reference is not None
                and np.max(np.abs(qpos - reference)) > arm_config.standstill_position_tolerance_rad
            ):
                raise SampleRejected("arm drifted during calibration capture")
            return qpos

        arm_before = stationary_qpos()
        last_stamp, last_color_frame = time.monotonic_ns(), -1
        poses = []
        for _ in range(self.config.capture_frames):
            deadline = time.monotonic() + self.config.frame_timeout_s
            while time.monotonic() < deadline:
                stationary_qpos(arm_before)
                frame = read_camera()
                if (
                    frame is not None
                    and frame.timestamp_ns > last_stamp
                    and frame.color_frame_number > last_color_frame
                    and sample_is_fresh(frame.timestamp_ns, camera_config.max_frame_age_s, time.monotonic_ns())
                ):
                    break
                time.sleep(0.01)
            else:
                raise SampleRejected("fresh calibration image unavailable")
            last_stamp, last_color_frame = frame.timestamp_ns, frame.color_frame_number
            _, pose = self.detect(frame.rgb)
            if pose is not None:
                poses.append(pose)
        arm_after = stationary_qpos(arm_before)
        return arm_after, self._average_marker_pose(poses)

    def _average_marker_pose(self, poses: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        if len(poses) < self.config.min_detected_frames:
            raise SampleRejected(
                f"marker has only {len(poses)}/{self.config.capture_frames} valid PnP frames, "
                f"need {self.config.min_detected_frames}"
            )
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
