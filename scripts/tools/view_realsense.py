from contextlib import ExitStack
import cv2
import numpy as np
from dexmani_real.calibration.io import load_camera_transforms, load_pointcloud_plane
from dexmani_real.cameras.realsense import open_realsense
from dexmani_real.geometry.pose import transform_points
from dexmani_real.geometry.projection import DepthProjector, unproject_depth
from dexmani_real.observations.point_cloud import PointCloudProcessor
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.ui.image import ImageViewer

def rgbd_panel(rgb: np.ndarray, depth_m: np.ndarray, *, depth_range_m: tuple[float, float]) -> np.ndarray:
    near_m, far_m = depth_range_m
    normalized = np.clip((depth_m - near_m) / (far_m - near_m), 0, 1)
    gray = (255 * (1 - normalized)).astype(np.uint8)

    height, width = depth_m.shape
    panel = np.empty((height, 2 * width, 3), dtype=np.uint8)
    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR, dst=panel[:, :width])

    depth_bgr = panel[:, width:]
    cv2.applyColorMap(gray, cv2.COLORMAP_JET, dst=depth_bgr)
    depth_bgr[depth_m == 0] = 0
    return panel

def _open_cloud_view(camera, runtime, stack):
    """首次打开点云时才加载外参和 Rerun，基础 RGB-D 预览无需标定。"""
    import rerun as rr

    path = runtime.environment.calibration_root / "cameras.json"
    snapshot = load_camera_transforms(path)(camera.snapshot)
    base_from_color = snapshot.T_xarm_base_from_color
    assert base_from_color is not None

    rr.init("RealSense", spawn=True)
    stack.callback(rr.disconnect)

    lower_m, upper_m = np.reshape(runtime.pointcloud.workspace, (2, 3))
    box = rr.Boxes3D(centers=[(lower_m + upper_m) / 2], half_sizes=[(upper_m - lower_m) / 2])
    rr.log("scene/workspace", box, static=True)

    for name, pose in (("base", np.eye(4)), ("camera", base_from_color)):
        axes = rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3], axis_length=0.15)
        rr.log("scene/" + name, axes, static=True)
    return rr, snapshot

def preview(runtime) -> None:
    show_cloud = False
    process_cloud = True
    rr = processor = None

    with ExitStack() as stack:
        camera = stack.enter_context(open_realsense(runtime.camera, depth=True, prioritize_fps=False))
        projector = DepthProjector(camera.snapshot)
        viewer = ImageViewer("RealSense | P=cloud S=raw/processed Q/Esc=quit")
        stack.callback(viewer.close)

        while (key := viewer.poll_key()) not in ("closed", "q", "\x1b"):
            if key == "p":
                show_cloud = not show_cloud
                if not show_cloud and rr:
                    rr.log("scene/cloud", rr.Clear(recursive=False))
            elif key == "s":
                process_cloud = not process_cloud

            frame = camera.read(timeout_s=0.3, latest=True)
            if frame is None:
                continue

            projection = projector.project(frame.depth, for_cloud=show_cloud)
            rgb = projector.color.apply(frame.rgb)
            panel = rgbd_panel(
                rgb, projection.color_z_m,
                depth_range_m=runtime.pointcloud.filter.depth_range_m,
            )
            viewer.show(panel)

            if not show_cloud:
                continue

            if rr is None:
                rr, snapshot = _open_cloud_view(camera, runtime, stack)
                base_from_depth = snapshot.T_xarm_base_from_depth

            if process_cloud:
                if processor is None:
                    processor = PointCloudProcessor(
                        snapshot, runtime.pointcloud, load_pointcloud_plane(runtime),
                    )
                points = processor.process_projected(projection, rgb)
                xyz_base, colors = points[:, :3], points[:, 3:6]
            else:
                pixels, colors = projection.color_samples(rgb)
                xyz_depth = unproject_depth(projector.rays, projection.native_m, pixels)
                xyz_base = transform_points(xyz_depth, base_from_depth)

            rr.log("scene/cloud", rr.Points3D(xyz_base, colors=colors))

if __name__ == "__main__":
    runtime, _ = ConfigParser("连接 RealSense 预览图像和点云").options()
    preview(runtime)
