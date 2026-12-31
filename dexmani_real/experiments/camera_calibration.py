import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
import cv2
import numpy as np
from dexmani_real.calibration.hand_eye import ARUCO_DICT_NAME, ArucoSampler, SampleRejected, solve_hand_eye
from dexmani_real.calibration.io import read_camera_calibrations
from dexmani_real.cameras.realsense import open_realsense
from dexmani_real.configs.real import RealConfig
from dexmani_real.experiments.jog import JOG_MOTION_KEYS, KeyboardTeleoperator
from dexmani_real.robots.errors import OperationCancelled
from dexmani_real.robots.standstill import within_standstill_speed
from dexmani_real.ui.image import ImageViewer
from dexmani_real.utils import reject_if, require, sample_is_fresh, utc_now
from dexmani_real.utils.io import write_json

class CameraCalibrator(KeyboardTeleoperator):
    operation_keys = KeyboardTeleoperator.operation_keys | {"space", "enter", "backspace", "x"}

    def __init__(self, runtime: RealConfig):
        require(not runtime.hand.enabled, "相机标定必须禁用 XHand")
        super().__init__(runtime)
        self.hand_eye = runtime.calibration.hand_eye
        self.output_path = runtime.environment.calibration_root / "cameras.json"

        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.worst_sample: int | None = None
        self.calibration_saved = False
        self.next_window_poll_ns = 0

    def run(self, termination_requested=None) -> int:
        try:
            with ExitStack() as self.resources:
                exit_code = super().run(termination_requested)
        except KeyboardInterrupt:
            return 130

        if (
            exit_code == 0
            and not self.calibration_saved
            and not (termination_requested and termination_requested())
        ):
            print("标定结束，未保存外参。")
            return 2
        return exit_code

    def start(self) -> None:
        print(
            f"ArUco {ARUCO_DICT_NAME}, ID={self.hand_eye.marker_id}, "
            f"{self.hand_eye.marker_size_m * 1000:g} mm"
        )
        print("标记固定在末端。拆除 XHand 或固定在 HOME。空格采样，Enter 保存，Backspace 撤销，X 剔除最差。")

        self.camera = self.resources.enter_context(
            open_realsense(self.runtime.camera, depth=False, prioritize_fps=False)
        )
        self.sampler = ArucoSampler(self.camera.snapshot.color, self.hand_eye)
        self.viewer = ImageViewer("ArUco Camera Calibration")
        self.resources.callback(self.viewer.close)
        self.show_preview()
        super().start()

    def check_services(self) -> None:
        super().check_services()
        now_ns = time.monotonic_ns()
        if now_ns >= self.next_window_poll_ns:
            self.next_window_poll_ns = now_ns + 16_000_000
            if self.viewer.poll_key() == "closed":
                self.motion.request_quit()

    def show_preview(self) -> None:
        # 点动期间只轮询，不为预览等待相机。
        frame = self.camera.read(timeout_s=0, latest=True)
        if frame is None:
            return

        preview_bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        corners_px, marker_pose = self.sampler.detect(preview_bgr)
        if corners_px is not None:
            cv2.polylines(preview_bgr, [np.rint(corners_px).astype(np.int32)], True, (0, 180, 255), 2)
        if marker_pose:
            sampler = self.sampler
            cv2.drawFrameAxes(
                preview_bgr, sampler.intrinsics, sampler.distortion,
                *marker_pose, self.hand_eye.marker_size_m / 2,
            )
        self.viewer.show(preview_bgr)

    def check_operation(self, epoch: int) -> None:
        self.next_window_poll_ns = 0
        reject_if(self.robot.operation_cancelled(epoch), "camera calibration cancelled", OperationCancelled)

    def prepare_jog(self, cancel_epoch: int) -> None:
        # 恢复点动前等待松键，避免延续上一次操作。
        while self.keys.snapshot() & JOG_MOTION_KEYS:
            self.check_operation(cancel_epoch)
            self.show_preview()
            time.sleep(0.01)
        self.check_operation(cancel_epoch)
        super().prepare_jog(cancel_epoch)

    def capture(self, check: Callable[[], None]) -> tuple[np.ndarray, np.ndarray]:
        camera = self.camera
        arm = self.robot.arm_config

        def stationary_qpos(reference=None) -> np.ndarray:
            check()
            state = self.robot.require_feedback(stage="camera calibration")
            qpos, qvel = state.arm["qpos"], state.arm["qvel"]
            require(within_standstill_speed(arm, qvel), "arm moving", SampleRejected)

            if reference is not None:
                drift_rad = np.max(np.abs(qpos - reference))
                if drift_rad > arm.standstill_position_tolerance_rad:
                    raise SampleRejected("arm drifted")
            return qpos

        initial_qpos = stationary_qpos()
        # 以确认静止的时刻为下界，排除相机队列中积压的旧帧。
        last_rgb_ns = time.monotonic_ns()
        marker_poses = []
        for _ in range(self.hand_eye.capture_frames):
            deadline_s = time.monotonic() + self.hand_eye.frame_timeout_s
            while time.monotonic() < deadline_s:
                stationary_qpos(initial_qpos)
                frame = camera.read(timeout_s=0)
                if frame is not None:
                    rgb_ns = frame.timing["rgb_timestamp_ns"]
                    if rgb_ns > last_rgb_ns and sample_is_fresh(
                        rgb_ns, self.runtime.camera.max_frame_age_s, time.monotonic_ns(),
                    ):
                        break
                time.sleep(0.01)
            else:
                raise SampleRejected("fresh calibration image unavailable")

            last_rgb_ns = rgb_ns
            image_bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
            _, marker_pose = self.sampler.detect(image_bgr)
            if marker_pose is not None:
                marker_poses.append(marker_pose)

        final_qpos = stationary_qpos(initial_qpos)
        return final_qpos, self.sampler.average_marker_pose(marker_poses)

    def handle_operation(self, events: list[str]) -> bool:
        self.show_preview()
        if super().handle_operation(events):
            return True

        for key in events:
            if key in {"backspace", "x"}:
                sample_idx = self.worst_sample if key == "x" else len(self.samples) - 1
                if self.samples and sample_idx is not None:
                    self.samples.pop(sample_idx)
                    self.worst_sample = None
                    print(f"已删除 #{sample_idx + 1}，剩余 {len(self.samples)} 组")
                continue

            if key not in {"space", "enter"} or self.motion.stop_signal.is_set():
                continue
            if (epoch := self.keys.accept_operation()) is None:
                return True

            self.robot.check_motion_allowed()
            self.robot.stop()
            check = partial(self.check_operation, epoch)
            check()
            self.worst_sample = None

            if key == "space":
                try:
                    qpos, camera_from_marker = self.capture(check)
                    check()
                    base_from_eef = self.solver.fk.forward(qpos)
                    self.samples.append((base_from_eef, camera_from_marker))
                    print(f"已采样 {len(self.samples)} / {self.hand_eye.min_samples}，请变换旋转轴")
                except SampleRejected as exc:
                    print(f"采样拒绝 {exc}")
            else:
                self.solve_and_save(check)
            self.prepare_jog(epoch)
            return True
        return False

    def solve_and_save(self, check: Callable[[], None]) -> None:
        base_from_eef = np.asarray([pose for pose, _ in self.samples])
        camera_from_marker = np.asarray([marker for _, marker in self.samples])
        try:
            result = solve_hand_eye(base_from_eef, camera_from_marker, self.hand_eye)
        except ValueError as exc:
            print(f"求解失败 {exc}")
            return

        check()
        self.worst_sample = result.worst_sample
        print(
            f"{result.method} RMS {result.position_rms_mm:.2f} mm / "
            f"{result.rotation_rms_deg:.2f} deg，最差 #{result.worst_sample + 1}"
        )
        if not result.quality_ok:
            print("残差超标。按 X 删除最差样本，补采后重算。")
            return

        cameras = read_camera_calibrations(self.output_path, missing_ok=True)
        cameras[self.camera.snapshot.serial] = {
            "T_base_from_camera": result.T_base_from_camera.tolist(),
            "calibration_capture": {
                "method": result.method,
                "position_rms_mm": result.position_rms_mm,
                "rotation_rms_deg": result.rotation_rms_deg,
                "settings": self.hand_eye.model_dump(),
                "marker_dictionary": ARUCO_DICT_NAME,
                "T_base_from_eef": base_from_eef.tolist(),
                "T_camera_from_marker": camera_from_marker.tolist(),
                "camera": asdict(self.camera.snapshot.color),
                "calibrated_at_utc": utc_now(),
            },
        }
        write_json(cameras, self.output_path, check_abort=check)
        self.calibration_saved = True
        print(f"外参已保存到 {self.output_path}")
