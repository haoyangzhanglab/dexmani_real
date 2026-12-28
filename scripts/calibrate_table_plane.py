from dataclasses import asdict
import numpy as np
from dexmani_real.calibration.table_plane import fit_table_from_depth
from dexmani_real.cameras.realsense import RealSenseCamera
from dexmani_real.datasets.raw.rgbd import camera_metadata
from dexmani_real.geometry.calibration import load_camera_transforms
from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import utc_now
from dexmani_real.utils.io import write_json

def calibrate_table(runtime):
    config = runtime.calibration.table_plane
    # 场景点云的 Z 范围可能不含桌面，只按 XY 裁剪。
    xy_bounds = np.reshape(runtime.pointcloud.workspace, (2, 3))[:, :2]
    root = runtime.environment.calibration_root
    path = root / "table_plane.json"
    extrinsics = load_camera_transforms(root / "cameras.json", serial=runtime.camera.serial)

    input("请清空桌面，按 Enter 采集深度。")
    with RealSenseCamera(runtime.camera, prioritize_fps=False).stream() as camera:
        serial = camera.active_serial
        snapshot = camera.snapshot(extrinsics(serial))
        # RGB 更新时可能复用深度帧，重复计入会改变平面拟合的权重。
        depth_by_id: dict[int, np.ndarray] = {}
        while len(depth_by_id) < config.capture_frames:
            frame = camera.wait_for_frame()
            depth_by_id.setdefault(frame["depth_frame_number"], frame["depth"])

    fit = fit_table_from_depth(depth_by_id.values(), snapshot, xy_bounds, runtime.pointcloud.filter, config)
    a, b, c, d = fit.plane_abcd
    print(f"相机 {serial}  ·  {a:.6f}x {b:+.6f}y {c:+.6f}z {d:+.6f} = 0")
    print(f"内点 {fit.inlier_ratio:.1%}，均方根残差 {fit.rms_residual_m * 1000:.2f} mm，倾角 {fit.tilt_deg:.2f}°")
    print("保存会更新场景点云去桌面使用的标定。")
    if input(f"写入 {path}？[y/N] ").strip().lower() not in {"y", "yes"}:
        return

    stats = asdict(fit)
    params = dict(zip("abcd", stats.pop("plane_abcd"), strict=True))
    params.update(fit=stats, settings=config.model_dump(), depth_filter=runtime.pointcloud.filter.model_dump())
    params.update(camera_metadata(snapshot), depth_geometry=NATIVE_RGBD, xy_bounds_m=xy_bounds.tolist())
    params["calibrated_at_utc"] = utc_now()
    write_json(params, path)
    print("桌面标定已保存。")

if __name__ == "__main__":
    cfg, _ = ConfigParser("通过相机深度标定桌面").options()
    calibrate_table(cfg)
