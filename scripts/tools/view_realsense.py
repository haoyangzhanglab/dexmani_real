from contextlib import ExitStack
import cv2
import numpy as np
from dexmani_real.calibration.io import load_camera_transforms, load_pointcloud_plane
from dexmani_real.cameras.realsense import RealSenseCamera
from dexmani_real.geometry.projection import DepthProjector, rectify_color
from dexmani_real.observations.point_cloud import PointCloudProcessor
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.ui.image import ImageViewer

def rgbd_panel(bgr: np.ndarray, depth_m: np.ndarray, *, depth_range_m: tuple[float, float]) -> np.ndarray:
    lower, upper = depth_range_m
    normalized = np.clip((depth_m - lower) / (upper - lower), 0, 1)
    gray = (255 * (1 - normalized)).astype(np.uint8)

    height, width = depth_m.shape
    panel = np.empty((height, 2 * width, 3), dtype=np.uint8)
    panel[:, :width] = bgr
    depth_bgr = panel[:, width:]
    cv2.applyColorMap(gray, cv2.COLORMAP_JET, dst=depth_bgr)
    depth_bgr[depth_m == 0] = 0
    return panel

def _open_cloud_view(camera, runtime, stack):
    """首次打开点云时才加载外参和 Rerun，基础 RGB-D 预览无需标定。"""
    import rerun as rr

    path = runtime.environment.calibration_root / "cameras.json"
    base_from_color = load_camera_transforms(path)(camera.active_serial)
    snapshot = camera.snapshot(base_from_color)

    rr.init("RealSense", spawn=True)
    stack.callback(rr.disconnect)
    low, high = np.reshape(runtime.pointcloud.workspace, (2, 3))
    box = rr.Boxes3D(centers=[(low + high) / 2], half_sizes=[(high - low) / 2])
    rr.log("scene/workspace", box, static=True)
    for name, pose in (("base", np.eye(4)), ("camera", base_from_color)):
        axes = rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3], axis_length=0.15)
        rr.log("scene/" + name, axes, static=True)
    return rr, snapshot

def preview(runtime):
    show_cloud = False
    processed = True
    rr = processor = None

    with ExitStack() as stack:
        camera = stack.enter_context(RealSenseCamera(runtime.camera, prioritize_fps=False).stream())
        projector = DepthProjector(camera.snapshot())
        viewer = ImageViewer("RealSense | P=cloud S=raw/processed Q/Esc=quit")
        stack.callback(viewer.close)

        while (key := viewer.poll_key()) not in ("closed", "q", "\x1b"):
            if key == "p":
                show_cloud = not show_cloud
                if not show_cloud and rr:
                    rr.log("scene/cloud", rr.Clear(recursive=False))
            elif key == "s":
                processed = not processed

            frame = camera.read(images=("bgr", "depth"))
            if frame is None:
                continue

            projection = projector.project(frame["depth"], for_cloud=show_cloud)
            bgr = rectify_color(frame["bgr"], projector.maps)
            viewer.show(rgbd_panel(
                bgr, projection.color_z_m,
                depth_range_m=runtime.pointcloud.filter.depth_range_m,
            ))
            if not show_cloud:
                continue

            if rr is None:
                rr, snapshot = _open_cloud_view(camera, runtime, stack)
                base_from_depth = snapshot.T_xarm_base_from_depth

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if processed:
                if processor is None:
                    processor = PointCloudProcessor(
                        snapshot, runtime.pointcloud, load_pointcloud_plane(runtime),
                    )
                points = processor.process_projected(projection, rgb)
                xyz_base, colors = points[:, :3], points[:, 3:6]
            else:
                pixels, colors = projection.color_samples(rgb)
                xyz_depth = (
                    projector.rays.reshape(-1, 3)[pixels]
                    * projection.native_m.ravel()[pixels, None]
                )
                xyz_base = xyz_depth @ base_from_depth[:3, :3].T + base_from_depth[:3, 3]

            rr.log("scene/cloud", rr.Points3D(xyz_base, colors=colors))

if __name__ == "__main__":
    cfg, _ = ConfigParser("连接 RealSense 预览图像和点云").options()
    preview(cfg)
