import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from functools import partial

import cv2
import numpy as np

from dexmani_real.calibration.hand_eye import ARUCO_DICT_NAME, ArucoSampler, SampleRejected, solve_hand_eye
from dexmani_real.cameras.realsense import RealSenseCamera
from dexmani_real.geometry.calibration import read_camera_calibrations
from dexmani_real.robots.commands import FeedbackUnavailable, OperationCancelled
from dexmani_real.teleoperators.keyboard import JOG_MOTION_KEYS, KeyboardTeleoperator
from dexmani_real.ui.cli import ConfigParser, run_session_cli
from dexmani_real.ui.image import ImageViewer
from dexmani_real.utils import require, sample_is_fresh, utc_now
from dexmani_real.utils.io import write_json


class CameraCalibrator(KeyboardTeleoperator):
    operation_keys = KeyboardTeleoperator.operation_keys | {"space", "enter", "backspace", "x"}

    def __init__(self, runtime):
        super().__init__(replace(runtime, hand=replace(runtime.hand, enabled=False)))
        self.hand_eye = runtime.calibration.hand_eye
        self.output_path = runtime.environment.calibration_root / "cameras.json"
        self.camera = RealSenseCamera(self.runtime.camera, depth_enabled=False, prioritize_fps=False)
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.worst_sample: int | None = None
        self.calibration_saved = False
        self.next_window_poll_ns = 0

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
        print(f"ArUco {ARUCO_DICT_NAME}, ID={self.hand_eye.marker_id}, {self.hand_eye.marker_size_m * 1000:g} mm")
        print("标记固定在末端。拆除 XHand 或固定在 HOME。空格采样，Enter 保存，Backspace 撤销，X 剔除最差。")
        self.resources.enter_context(self.camera.stream())
        self.sampler = ArucoSampler(self.camera.color_intrinsics, self.hand_eye)
        self.viewer = ImageViewer("ArUco Camera Calibration")
        self.resources.callback(self.viewer.close)
        self.show_preview()
        super().start()

    def check_services(self):
        super().check_services()
        now = time.monotonic_ns()
        if now >= self.next_window_poll_ns:
            self.next_window_poll_ns = now + 16_000_000
            if self.viewer.poll_key() == "closed":
                self.motion.request_quit()

    def show_preview(self):
        # 点动期间只轮询，不为预览等待相机。
        frame = self.camera.read(timeout_s=0)
        if not frame:
            return
        image = cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)
        corners, pose = self.sampler.detect(frame["rgb"])
        if corners is not None:
            cv2.polylines(image, [np.rint(corners).astype(np.int32)], True, (0, 180, 255), 2)
        if pose:
            sampler = self.sampler
            cv2.drawFrameAxes(image, sampler.intrinsics, sampler.distortion, *pose, self.hand_eye.marker_size_m / 2)
        self.viewer.show(image)

    def check_operation(self, epoch):
        self.next_window_poll_ns = 0
        self.robot.check_health()
        require(self.motion.operation_current(epoch), "camera calibration cancelled", OperationCancelled)

    def prepare_jog(self, cancel_epoch: int) -> None:
        # 等待上一次操作期间按住的点动键释放，再恢复发送新目标。
        while self.keys.snapshot() & JOG_MOTION_KEYS:
            self.check_operation(cancel_epoch)
            self.show_preview()
            time.sleep(0.01)
        self.check_operation(cancel_epoch)
        super().prepare_jog(cancel_epoch)

    def capture(self, check):
        camera, arm_cfg = self.camera, self.robot.arm_config

        def stationary_qpos(reference=None):
            check()
            state = self.robot.read_state()
            require(state.arm_fresh(arm_cfg, time.monotonic_ns()), "stale arm feedback", FeedbackUnavailable)
            q, v = state.arm["qpos"][0], state.arm["qvel"][0]
            require(arm_cfg.within_standstill_speed(v), "arm moving", SampleRejected)
            if reference is not None and np.max(np.abs(q - reference)) > arm_cfg.standstill_position_tolerance_rad:
                raise SampleRejected("arm drifted")
            return q

        arm_before = stationary_qpos()
        last_stamp, last_color_frame = time.monotonic_ns(), -1
        poses = []
        for _ in range(self.hand_eye.capture_frames):
            deadline = time.monotonic() + self.hand_eye.frame_timeout_s
            while time.monotonic() < deadline:
                stationary_qpos(arm_before)
                frame = camera.read(timeout_s=0)
                if (
                    frame
                    and frame["timestamp_ns"] > last_stamp
                    and frame["color_frame_number"] > last_color_frame
                    and sample_is_fresh(frame["timestamp_ns"], camera.config.max_frame_age_s, time.monotonic_ns())
                ):
                    break
                time.sleep(0.01)
            else:
                raise SampleRejected("fresh calibration image unavailable")
            last_stamp, last_color_frame = frame["timestamp_ns"], frame["color_frame_number"]
            _, pose = self.sampler.detect(frame["rgb"])
            if pose is not None:
                poses.append(pose)
        arm_after = stationary_qpos(arm_before)
        return arm_after, self.sampler.average_marker_pose(poses)

    def handle_operation(self, events):
        self.show_preview()
        if "r" in events:
            return super().handle_operation(events)
        for key in events:
            if key in {"backspace", "x"}:
                i = self.worst_sample if key == "x" else len(self.samples) - 1
                if self.samples and i is not None:
                    self.samples.pop(i)
                    self.worst_sample = None
                    print(f"已删除 #{i + 1}，剩余 {len(self.samples)} 组")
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
                    q, marker = self.capture(check)
                    check()
                    self.samples.append((self.solver.fk.forward(q), marker))
                    print(f"已采样 {len(self.samples)} / {self.hand_eye.min_samples}，请变换旋转轴")
                except SampleRejected as exc:
                    print(f"采样拒绝 {exc}")
            else:
                self.solve_and_save(check)
            self.prepare_jog(epoch)
            return True
        return False

    def solve_and_save(self, check):
        if len(self.samples) < self.hand_eye.min_samples:
            print(f"至少需要 {self.hand_eye.min_samples} 组有效样本")
            return
        eef, markers = map(np.stack, zip(*self.samples, strict=True))
        try:
            result = solve_hand_eye(eef, markers, self.hand_eye)
        except ValueError as exc:
            print(f"求解失败 {exc}")
            return
        check()
        self.worst_sample = result.worst_sample
        print(
            f"{result.method} RMS {result.position_rms_mm:.2f} mm / {result.rotation_rms_deg:.2f} deg，最差 #{result.worst_sample + 1}"
        )
        if not result.quality_ok:
            print("残差超标。按 X 删除最差样本，补采后重算。")
            return
        metadata = asdict(result)
        transform = metadata.pop("T_base_from_camera")
        metadata.update(settings=asdict(self.hand_eye), marker_dictionary=ARUCO_DICT_NAME, sample_count=len(eef))
        metadata.update(T_base_from_eef=eef.tolist(), T_camera_from_marker=markers.tolist())
        metadata.update(camera=asdict(self.camera.color_intrinsics), calibrated_at_utc=utc_now())
        cameras = read_camera_calibrations(self.output_path, missing_ok=True)
        cameras[self.camera.active_serial] = {"T_base_from_camera": transform.tolist(), "calibration_capture": metadata}
        write_json(cameras, self.output_path, check_abort=check)
        self.calibration_saved = True
        print(f"外参已保存到 {self.output_path}")


if __name__ == "__main__":
    with ConfigParser("通过真机点动标定相机外参").options() as (cfg, _):
        raise SystemExit(run_session_cli(CameraCalibrator(cfg).run))
