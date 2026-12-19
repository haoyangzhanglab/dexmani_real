"""用空桌面的多帧 RealSense 深度拟合基座系桌面平面，确认后保存。"""

import argparse
from pathlib import Path

from dexmani_real.calibration.table_plane import collect_table_plane, save_table_plane
from dexmani_real.configs.calibration_io import load_camera_transforms, resolve_table_plane_path
from dexmani_real.configs.real import load_config
from dexmani_real.devices.camera import RealSenseCamera
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.utils.log import configure_logging


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置")
    parser.add_argument("--camera-calibration", type=Path, help="包含当前相机序列号的外参 JSON")
    args = parser.parse_args(argv)
    runtime = load_config(args.config)
    runtime.camera.validate()
    xy_bounds = runtime.pointcloud.workspace_bounds(xy_only=True)
    path = resolve_table_plane_path(runtime.environment.table_plane_path)
    extrinsics = load_camera_transforms(args.camera_calibration, serial=runtime.camera.serial)
    configure_logging()

    input("请清空桌面，按 Enter 采集深度。")
    with RealSenseCamera(runtime.camera, prioritize_fps=False).stream() as camera:
        serial = camera.active_serial
        snapshot = CameraSnapshot(serial, camera.color_intrinsics, camera.depth_scale_m, extrinsics(serial))
        fit = collect_table_plane(camera, snapshot, xy_bounds)

    a, b, c, d = fit.plane_abcd
    print(f"相机 {serial}  ·  {a:.6f}x {b:+.6f}y {c:+.6f}z {d:+.6f} = 0")
    print(f"内点 {fit.inlier_ratio:.1%}，均方根残差 {fit.rms_residual_m * 1000:.2f} mm，倾角 {fit.tilt_deg:.2f}°")
    print("保存会更新点云去桌面和 HOME 碰撞检查使用的桌面标定。")
    if input(f"写入 {path}？[y/N] ").strip().lower() in {"y", "yes"}:
        save_table_plane(path, fit, snapshot, xy_bounds)
        print("桌面标定已保存。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
