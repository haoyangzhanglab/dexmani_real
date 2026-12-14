"""预览 RealSense RGB-D、可选拟合桌面，处理一帧点云后关闭相机静态查看。"""

import argparse
import time
from contextlib import closing
from pathlib import Path
from typing import cast

import numpy as np

from dexmani_real.calibration.table_plane import fit_table_plane, save_table_plane
from dexmani_real.config.calibration import load_camera_extrinsics, load_table_plane, resolve_table_plane_path
from dexmani_real.config.real import load_config
from dexmani_real.geometry.camera import CameraSnapshot, depth_points_in_base
from dexmani_real.perception.pointcloud import PointCloudProcessor, filter_depth
from dexmani_real.sensors.realsense import CameraFrame, RealSenseCamera
from dexmani_real.utils.log import configure_logging
from dexmani_real.visualization.image import ImageViewer, rgbd_panel
from dexmani_real.visualization.pointcloud import PointCloudViewer

VIS_DEPTH_RANGE_M = (0.3, 2.5)
TABLE_CALIBRATION_FRAMES = 5
MAX_CALIBRATION_POINTS_PER_FRAME = 30_000


def capture_frame(camera: RealSenseCamera) -> CameraFrame:
    """等待相机读取边界校验过的对齐帧；停流错误由相机报告。"""
    while (frame := camera.read()) is None:
        pass
    return frame


def calibrate_table_plane(
    *, camera: RealSenseCamera, T_xarm_base_from_color: np.ndarray, bounds: np.ndarray, plane_path: Path
) -> tuple[float, float, float, float]:
    depth_scale_m = cast(float, camera.depth_scale_m)
    lower_xy, upper_xy = bounds[:, :2]
    input("桌面标定，请移走可见桌面上的物体，按 Enter 采集多帧深度。")

    # 同一深度帧可与多张彩色图配对，每个源帧只参与一次拟合。
    depth_frames: dict[int, np.ndarray] = {}
    while len(depth_frames) < TABLE_CALIBRATION_FRAMES:
        frame = capture_frame(camera)
        assert frame.depth_frame_number is not None and frame.depth is not None
        depth_frames.setdefault(frame.depth_frame_number, frame.depth)

    point_batches: list[np.ndarray] = []
    for depth_raw in depth_frames.values():
        depth_m = depth_raw.astype(np.float32) * depth_scale_m
        points, _, _ = depth_points_in_base(
            depth_m, filter_depth(depth_m), camera.color_intrinsics, T_xarm_base_from_color
        )
        # 标定仅限制 XY；Z 边界会单侧截断桌面噪声并偏移拟合高度。
        xy = points[:, :2]
        points = points[np.all((xy >= lower_xy) & (xy <= upper_xy), axis=1)]
        if len(points) > MAX_CALIBRATION_POINTS_PER_FRAME:
            indices = np.linspace(0, len(points) - 1, MAX_CALIBRATION_POINTS_PER_FRAME, dtype=np.intp)
            points = points[indices]
        point_batches.append(points)
    fit = fit_table_plane(np.concatenate(point_batches))

    a, b, c, d = fit.plane_abcd
    print(f"  Plane: {a:.6f}x + {b:.6f}y + {c:.6f}z + {d:.6f} = 0")
    print(
        f"  Support: {fit.inlier_points}/{fit.evaluated_points} "
        f"({fit.inlier_ratio * 100:.1f}%), RMS={fit.rms_residual_m * 1000:.2f} mm, "
        f"tilt={fit.tilt_deg:.2f} deg"
    )

    print("保存会更新点云去桌面和 HOME 碰撞检查使用的桌面标定。")
    if input(f"写入 {plane_path}？[y/N] ").strip().lower() in {"y", "yes"}:
        save_table_plane(plane_path, fit)
        print("桌面标定已保存。")
    else:
        print("未修改标定文件。")
    return fit.plane_abcd


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置")
    parser.add_argument("--camera-calibration", type=Path)
    args = parser.parse_args(argv)

    fit_requested = input("是否重新标定桌面？[y/N] ").strip().lower() in {"y", "yes"}
    runtime = load_config(path=args.config)
    runtime.camera.validate()
    config = runtime.pointcloud
    bounds = config.validate()
    table_plane = (
        load_table_plane(runtime.environment.table_plane_path) if config.remove_table and not fit_requested else None
    )
    configure_logging()
    camera = RealSenseCamera(runtime.camera, depth_enabled=True, auto_exposure_priority=None)
    with camera.stream():
        print(f"Connected: {camera.active_serial}")
        frame = capture_frame(camera)
        depth_m = cast(np.ndarray, frame.depth).astype(np.float32) * cast(float, camera.depth_scale_m)
        lower, upper = VIS_DEPTH_RANGE_M
        valid = np.isfinite(depth_m) & (depth_m >= lower) & (depth_m <= upper)
        print(f"Depth display range [{lower:.2f}, {upper:.2f}] m: {int(valid.sum())}/{depth_m.size} pixels")
        with closing(ImageViewer("RGB-D diagnostic | Enter=continue Q/Esc=quit")) as preview:
            preview.show(rgbd_panel(frame.rgb, depth_m, depth_range_m=VIS_DEPTH_RANGE_M))
            while True:
                events = preview.poll_events()
                if any(key in {"q", "esc", "closed"} for key in events):
                    return 0
                if "enter" in events:
                    break
                time.sleep(0.01)
        base_from_color = cast(np.ndarray, load_camera_extrinsics(camera.active_serial, args.camera_calibration))
        if fit_requested:
            fitted = calibrate_table_plane(
                camera=camera,
                T_xarm_base_from_color=base_from_color,
                bounds=bounds,
                plane_path=resolve_table_plane_path(runtime.environment.table_plane_path),
            )
            table_plane = fitted if config.remove_table else None

        # 标定与预览后重新采集，用于点云处理与静态查看。
        frame = capture_frame(camera)
        snapshot = CameraSnapshot(camera.active_serial, camera.color_intrinsics, camera.depth_scale_m, base_from_color)
        processor = PointCloudProcessor(snapshot, config, table_plane)
        started = time.perf_counter()
        result = processor.process(cast(np.ndarray, frame.depth), frame.rgb)
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(f"Point-cloud processing: {config}")
        print(f"Output: {len(result)} points ({elapsed_ms:.1f} ms)")

    # 采集全部结束且相机成功关闭后才创建静态点云窗口。
    with closing(PointCloudViewer(workspace=config.workspace, base_from_color=base_from_color)) as viewer:
        viewer.update(result)
        while not any(key in {"q", "esc", "closed"} for key in viewer.poll_events()):
            time.sleep(0.01)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
