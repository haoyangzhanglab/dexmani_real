"""相机标定会话。在同一窗口点动机械臂、预览 ArUco 并采样。"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.cameras.realsense import RealSenseCamera
from dexmani_real.configs.real import HandEyeConfig
from dexmani_real.geometry.calibration import save_camera_calibration
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.robots.commands import FeedbackUnavailable, OperationCancelled
from dexmani_real.teleoperators.keyboard import JOG_MOTION_KEYS, KeyboardTeleoperator
from dexmani_real.ui.image import ImageViewer
from dexmani_real.utils import require
from dexmani_real.utils.timing import sample_is_fresh

if TYPE_CHECKING:
    from dexmani_real.configs.real import CameraConfig, RealConfig, XArm7Config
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
        read_camera: Callable[[], dict | None],
        read_arm: Callable[[], np.void],
        *,
        camera_config: CameraConfig,
        arm_config: XArm7Config,
    ) -> tuple[np.ndarray, np.ndarray]:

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
                    and frame["timestamp_ns"] > last_stamp
                    and frame["color_frame_number"] > last_color_frame
                    and sample_is_fresh(frame["timestamp_ns"], camera_config.max_frame_age_s, time.monotonic_ns())
                ):
                    break
                time.sleep(0.01)
            else:
                raise SampleRejected("fresh calibration image unavailable")
            last_stamp, last_color_frame = frame["timestamp_ns"], frame["color_frame_number"]
            _, pose = self.detect(frame["rgb"])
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
    check_excitation(eef_poses[:, :3, :3], config)
    # Eye-to-hand 的输入方向是 T_eef_from_base。
    eef_from_base = np.linalg.inv(eef_poses)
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
    for index, axis in enumerate(axes[:-1]):
        if np.any(np.abs(axes[index + 1 :] @ axis) <= threshold):
            return
    raise ValueError("insufficient hand-eye excitation; add rotation about another direction")


def closed_loop_errors(transform, eef_from_base, marker_poses):
    marker_in_eef = eef_from_base @ transform @ marker_poses
    positions = marker_in_eef[:, :3, 3]
    position_errors = np.linalg.norm(positions - positions.mean(axis=0), axis=1) * 1000
    rotations = Rotation.from_matrix(marker_in_eef[:, :3, :3])
    rotation_errors = np.rad2deg((rotations.mean().inv() * rotations).magnitude())
    return position_errors, rotation_errors


WINDOW_POLL_NS = 16_000_000


def _marker_preview(rgb: np.ndarray, sampler: ArucoSampler) -> tuple[np.ndarray, str]:
    preview = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    corners, pose = sampler.detect(rgb)
    if corners is None:
        return preview, "NOT FOUND"
    color = (0, 200, 0) if pose is not None else (0, 160, 255)
    cv2.polylines(preview, [np.rint(corners).astype(np.int32)], True, color, 2, cv2.LINE_AA)
    if pose is None:
        return preview, "POSE REJECTED"
    rvec, tvec = pose
    cv2.drawFrameAxes(preview, sampler.intrinsics, sampler.distortion, rvec, tvec, sampler.config.marker_size_m / 2)
    return preview, "OK"


class CameraCalibrator(KeyboardTeleoperator):
    operation_keys = KeyboardTeleoperator.operation_keys | {"space", "enter", "backspace", "x"}

    def __init__(self, runtime: RealConfig, *, output_path: str | Path):
        super().__init__(replace(runtime, hand=replace(runtime.hand, enabled=False)))
        self.hand_eye = runtime.calibration.hand_eye
        self.output_path = Path(output_path).expanduser().resolve()
        self.camera = RealSenseCamera(self.runtime.camera, depth_enabled=False, prioritize_fps=False)
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.worst_sample: int | None = None
        self.calibration_saved = False
        self.preview_timestamp_ns = 0
        self.next_window_poll_ns = 0
        self.marker_status = "WAITING FOR RGB"
        self.status = "Collect stationary poses with varied rotations."

    def run(self, termination_requested=None) -> int:
        try:
            with ExitStack() as resources:
                self.resources = resources
                exit_code = super().run(termination_requested)
        except KeyboardInterrupt:
            return 130
        if exit_code == 0 and not self.calibration_saved and not (termination_requested and termination_requested()):
            print("标定结束，未保存外参。")
            return 2
        return exit_code

    def start(self) -> None:
        print(
            f"ArUco {ARUCO_DICT_NAME}, ID={self.hand_eye.marker_id}, 边长 {self.hand_eye.marker_size_m * 1000:.1f} mm"
        )
        print("将标记刚性固定在末端。拆除 XHand 或将其固定在配置的 HOME 姿态。")
        print("Space 停稳采样，Enter 求解，Backspace 撤销，X 剔除最差样本。")
        print(f"标定合格后更新外参文件：{self.output_path}")
        self.resources.enter_context(self.camera.stream())
        self.sampler = ArucoSampler(self.camera.color_intrinsics, self.hand_eye)
        self.preview = np.zeros((*self.runtime.camera.image_shape, 3), dtype=np.uint8)
        self.viewer = ImageViewer("ArUco Camera Calibration")
        self.resources.callback(self.viewer.close)
        self.show_preview()
        super().start()

    def poll_window(self, *, force: bool = False) -> None:
        now_ns = time.monotonic_ns()
        if not self.motion.quit_requested and (force or now_ns >= self.next_window_poll_ns):
            self.next_window_poll_ns = now_ns + WINDOW_POLL_NS
            if "closed" in self.viewer.poll_events():
                self.motion.request_quit()

    def check_services(self) -> None:
        self.poll_window()
        super().check_services()

    def show_preview(self, status: str | None = None) -> None:
        # 预览不能用 SDK 的阻塞等待，避免它耗尽点动命令的租期。
        frame = self.camera.read(timeout_s=0)
        if frame is not None:
            self.preview, self.marker_status = _marker_preview(frame["rgb"], self.sampler)
            self.preview_timestamp_ns = frame["timestamp_ns"]
        marker = self.marker_status
        if self.preview_timestamp_ns and not sample_is_fresh(
            self.preview_timestamp_ns, self.runtime.camera.max_frame_age_s, time.monotonic_ns()
        ):
            marker = "STALE"
        image = self.preview.copy()
        lines = (
            f"Marker: {marker}   Samples: {len(self.samples)}/{self.hand_eye.min_samples}",
            "WASD/arrows/IJKL: jog   R: HOME   Q: quit   Esc: stop",
            "Space: sample   Enter: solve   Backspace: undo   X: remove worst",
            self.status if status is None else status,
        )
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_width = max(cv2.getTextSize(line, font, 0.48, 1)[0][0] for line in lines)
        scale = 0.48 * min(1.0, max(1, image.shape[1] - 16) / text_width)
        for row, line in enumerate(lines):
            origin = (8, 22 + row * 22)
            cv2.putText(image, line, origin, font, scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, line, origin, font, scale, (255, 255, 255), 1, cv2.LINE_AA)
        self.viewer.show(image)

    def check_operation(self, cancel_epoch: int, *, force_window_poll: bool = False) -> None:
        if force_window_poll:
            self.poll_window(force=True)
        self.robot.check_health()
        if not self.motion.operation_current(cancel_epoch):
            raise OperationCancelled("camera calibration operation cancelled")

    def prepare_jog(self, cancel_epoch: int) -> None:
        # 等待上一次操作期间按住的点动键释放，再恢复发送新目标。
        while self.keys.snapshot() & JOG_MOTION_KEYS:
            self.check_operation(cancel_epoch)
            self.show_preview("Release jog keys to continue.")
            time.sleep(0.01)
        self.check_operation(cancel_epoch, force_window_poll=True)
        super().prepare_jog(cancel_epoch)

    def handle_operation(self, events: list[str]) -> bool:
        if "r" in events:
            self.poll_window(force=True)
            if self.motion.accepts_operations:
                self.show_preview("Returning to HOME. See terminal.")
            return super().handle_operation(events)

        for key in events:
            if key in {"backspace", "x"}:
                self._remove_sample(worst=key == "x")
                continue
            if key not in {"space", "enter"} or self.motion.stop_signal.is_set():
                continue
            if key == "enter" and len(self.samples) < self.hand_eye.min_samples:
                self.status = f"Need at least {self.hand_eye.min_samples} valid samples."
                print(f"至少需要 {self.hand_eye.min_samples} 组有效样本，当前 {len(self.samples)} 组。", flush=True)
                continue
            cancel_epoch = self.keys.accept_operation()
            if cancel_epoch is None:
                return True
            self.robot.check_motion_allowed()
            self.robot.stop()
            self.check_operation(cancel_epoch)
            if key == "space":
                self.capture_sample(cancel_epoch)
            else:
                self.solve_and_save(cancel_epoch)
            self.prepare_jog(cancel_epoch)
            return True
        self.show_preview("Jog stopped. Press R for HOME." if self.motion.stop_signal.is_set() else None)
        return False

    def _remove_sample(self, *, worst: bool) -> None:
        index = self.worst_sample if worst else len(self.samples) - 1
        if index is None:
            self.status = "Enter to solve before removing the worst sample."
            return
        if self.samples:
            self.samples.pop(index)
            self.worst_sample = None
            self.status = f"Removed sample #{index + 1}. Enter to recompute."
            print(f"已移除样本 #{index + 1}，还剩 {len(self.samples)} 组。按 Enter 重算。")

    def capture_sample(self, cancel_epoch: int) -> None:
        def read_arm() -> np.void:
            self.check_operation(cancel_epoch)
            arm = cast(np.void, self.robot.read_state().arm[0])
            if not sample_is_fresh(arm["timestamp_ns"], self.runtime.arm.feedback_max_age_s, time.monotonic_ns()):
                raise FeedbackUnavailable("calibration arm feedback unavailable/stale")
            return arm

        self.show_preview("Capturing stationary pose...")
        try:
            qpos, marker_pose = self.sampler.capture(
                self.camera.read, read_arm, camera_config=self.runtime.camera, arm_config=self.runtime.arm
            )
        except SampleRejected as exc:
            print(f"采样拒绝：{exc}", flush=True)
            self.status = "Sample rejected. See terminal."
            return
        eef = self.solver.fk.forward(qpos)
        self.check_operation(cancel_epoch, force_window_poll=True)
        self.samples.append((eef, marker_pose))
        self.worst_sample = None
        self.status = f"Captured sample #{len(self.samples)}."
        print(f"已采样 #{len(self.samples)}", flush=True)

    def solve_and_save(self, cancel_epoch: int) -> None:
        self.worst_sample = None
        self.show_preview("Solving hand-eye calibration...")
        eef, markers = (np.stack(poses) for poses in zip(*self.samples, strict=True))
        try:
            result = solve_hand_eye(eef, markers, self.hand_eye)
        except ValueError as exc:
            print(f"求解失败：{exc}", flush=True)
            self.status = "Solve failed. See terminal."
            return
        self.check_operation(cancel_epoch)
        self.worst_sample = result.worst_sample
        residual = f"{result.position_rms_mm:.2f} mm / {result.rotation_rms_deg:.2f} deg"
        worst = result.worst_sample + 1
        print(f"{result.method}: RMS {residual}，最差样本 #{worst}", flush=True)
        if not result.quality_ok:
            self.status = f"High residual: {residual}   Worst #{worst}"
            print("外参质量未达标。按 X 移除最差样本，补采后按 Enter 重算。", flush=True)
            return

        intrinsics = self.camera.color_intrinsics
        metadata = {
            "settings": asdict(self.hand_eye),
            "width": intrinsics.width,
            "height": intrinsics.height,
            "intrinsics": intrinsics.matrix().tolist(),
            "distortion": list(intrinsics.distortion_coeffs),
            "distortion_model": intrinsics.distortion_model,
            "marker_dictionary": ARUCO_DICT_NAME,
            "T_base_from_eef": eef.tolist(),
            "T_camera_from_marker": markers.tolist(),
            "method": result.method,
            "sample_count": len(self.samples),
            "position_rms_mm": result.position_rms_mm,
            "rotation_rms_deg": result.rotation_rms_deg,
            "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_camera_calibration(
            result.T_base_from_camera,
            self.camera.active_serial,
            self.output_path,
            calibration_capture=metadata,
            check_abort=lambda: self.check_operation(cancel_epoch, force_window_poll=True),
        )
        self.calibration_saved = True
        self.status = f"Saved: {result.method}   RMS {residual}   Worst #{worst}"
        print(f"外参已保存：{self.output_path}（相机 {self.camera.active_serial}）", flush=True)
