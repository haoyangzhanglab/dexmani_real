"""用空桌面的多帧 RealSense 深度拟合基座系桌面平面，确认后保存。"""

from pathlib import Path

from dexmani_real.calibration.table_plane import collect_table_plane, save_table_plane
from dexmani_real.cameras.realsense import RealSenseCamera
from dexmani_real.geometry.calibration import load_camera_transforms, resolve_table_plane_path
from dexmani_real.ui import cli
from dexmani_real.utils.log import configure_logging


def main(argv=None) -> int:
    parser = cli.experiment_parser(__doc__)
    parser.add_argument("--camera-calibration", type=Path, help="包含当前相机序列号的外参 JSON")
    runtime, args = cli.parse_experiment(parser, argv)
    if args.print_config:
        cli.print_config(runtime, vars(args), ("camera", "environment", "pointcloud", "calibration.table_plane"))
        return 0
    config = runtime.calibration.table_plane
    runtime.camera.validate()
    xy_bounds = runtime.pointcloud.workspace_bounds(xy_only=True)
    path = resolve_table_plane_path(runtime.environment.table_plane_path)
    extrinsics = load_camera_transforms(args.camera_calibration, serial=runtime.camera.serial)
    configure_logging()

    input("请清空桌面，按 Enter 采集深度。")
    with RealSenseCamera(runtime.camera, prioritize_fps=False).stream() as camera:
        serial = camera.active_serial
        snapshot = camera.snapshot(extrinsics(serial))
        fit = collect_table_plane(camera, snapshot, xy_bounds, runtime.pointcloud.filter, config)

    a, b, c, d = fit.plane_abcd
    print(f"相机 {serial}  ·  {a:.6f}x {b:+.6f}y {c:+.6f}z {d:+.6f} = 0")
    print(f"内点 {fit.inlier_ratio:.1%}，均方根残差 {fit.rms_residual_m * 1000:.2f} mm，倾角 {fit.tilt_deg:.2f}°")
    print("保存会更新场景点云去桌面使用的标定。")
    if input(f"写入 {path}？[y/N] ").strip().lower() in {"y", "yes"}:
        save_table_plane(path, fit, snapshot, xy_bounds, config=config, filters=runtime.pointcloud.filter)
        print("桌面标定已保存。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
