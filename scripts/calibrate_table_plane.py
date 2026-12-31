from dataclasses import asdict
import numpy as np
from dexmani_real.calibration.io import load_camera_transforms
from dexmani_real.calibration.table_plane import fit_table_from_depth, require_calibration
from dexmani_real.cameras.realsense import open_realsense
from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import utc_now
from dexmani_real.utils.io import write_json

def calibrate_table(runtime) -> None:
    require_calibration()
    config = runtime.calibration.table_plane
    xy_bounds_m = np.reshape(runtime.pointcloud.workspace, (2, 3))[:, :2]

    root = runtime.environment.calibration_root
    path = root / "table_plane.json"
    extrinsics = load_camera_transforms(root / "cameras.json", serial=runtime.camera.serial)

    input("请清空桌面，按 Enter 采集深度。")
    with open_realsense(runtime.camera, depth=True, prioritize_fps=False) as camera:
        snapshot = extrinsics(camera.snapshot)

        # RGB 更新时可能复用深度帧，重复计入会改变平面拟合的权重。
        depth_by_id: dict[int, np.ndarray] = {}
        while len(depth_by_id) < config.capture_frames:
            frame = camera.read()
            depth_id = frame.timing["depth_frame_number"]
            if depth_id not in depth_by_id:
                depth_by_id[depth_id] = frame.depth.copy()

    fit = fit_table_from_depth(
        depth_by_id.values(), snapshot, xy_bounds_m,
        runtime.pointcloud.filter, config,
    )

    a, b, c, d = fit.plane_abcd
    print(f"相机 {snapshot.serial}  ·  {a:.6f}x {b:+.6f}y {c:+.6f}z {d:+.6f} = 0")
    print(
        f"内点 {fit.inlier_ratio:.1%}，均方根残差 {fit.rms_residual_m * 1000:.2f} mm，"
        f"倾角 {fit.tilt_deg:.2f}°，XY 短主轴标准差 {fit.xy_std_m * 1000:.1f} mm"
    )

    print("保存会更新场景点云去桌面和手动 HOME 安全检查使用的标定。")
    if input(f"写入 {path}？[y/N] ").strip().lower() not in {"y", "yes"}:
        return

    stats = asdict(fit)
    depth = snapshot.require_depth()
    assert snapshot.T_xarm_base_from_color is not None
    params = dict(zip("abcd", stats.pop("plane_abcd"), strict=True))
    params.update(
        fit=stats,
        settings=config.model_dump(),
        depth_filter=runtime.pointcloud.filter.model_dump(),
        camera_serial=snapshot.serial,
        T_base_from_camera=snapshot.T_xarm_base_from_color.tolist(),
        depth_geometry=NATIVE_RGBD,
        depth_intrinsics=asdict(depth.intrinsics),
        depth_scale_m=depth.scale_m,
        T_color_from_depth=depth.T_color_from_depth.tolist(),
        xy_bounds_m=xy_bounds_m.tolist(),
        calibrated_at_utc=utc_now(),
    )
    write_json(params, path)
    print("桌面标定已保存。")

if __name__ == "__main__":
    runtime, _ = ConfigParser("通过相机深度标定桌面").options()
    calibrate_table(runtime)
