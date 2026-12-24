from contextlib import ExitStack
from importlib import import_module

import cv2
import numpy as np

from dexmani_real.cameras.realsense import RealSenseCamera
from dexmani_real.geometry.calibration import load_camera_transforms
from dexmani_real.geometry.camera import DepthProjector, pinhole_rgb
from dexmani_real.observations.point_cloud import PointCloudProcessor
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.ui.image import ImageViewer


def rgbd_panel(rgb: np.ndarray, depth_m: np.ndarray, *, depth_range_m: tuple[float, float]) -> np.ndarray:
    lower, upper = depth_range_m
    valid = np.isfinite(depth_m) & (depth_m > 0)
    safe = np.where(valid, depth_m, lower)
    gray = (255 * (1 - np.clip((safe - lower) / (upper - lower), 0, 1))).astype(np.uint8)
    image = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    image[~valid] = 0
    return np.hstack((cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), image))


def preview(runtime):
    mode, enabled = "processed", False
    rr = processor = None
    with ExitStack() as stack:
        camera = stack.enter_context(RealSenseCamera(runtime.camera, prioritize_fps=False).stream())
        projector = DepthProjector(camera.snapshot())
        viewer = ImageViewer("RealSense | P=cloud S=raw/processed Q/Esc=quit")
        stack.callback(viewer.close)
        while (key := viewer.poll_key()) not in ("closed", "q", "\x1b"):
            if key == "p":
                enabled = not enabled
                if not enabled and rr:
                    rr.log("scene/cloud", rr.Clear(recursive=False))
            if key == "s":
                mode = "raw" if mode == "processed" else "processed"
            frame = camera.read()
            if frame is None:
                continue
            proj = projector.project(frame["depth"])
            rgb = pinhole_rgb(frame["rgb"], projector.maps)
            viewer.show(rgbd_panel(rgb, proj.color_z_m, depth_range_m=runtime.pointcloud.filter.depth_range_m))
            if not enabled:
                continue
            if rr is None:
                rr = import_module("rerun")
                path = runtime.environment.calibration_root / "cameras.json"
                transform = load_camera_transforms(path)(camera.active_serial)
                assert transform is not None
                snapshot = camera.snapshot(transform)
                rr.init("RealSense", spawn=True)
                stack.callback(rr.disconnect)
                low, high = np.reshape(runtime.pointcloud.workspace, (2, 3))
                box = rr.Boxes3D(centers=[(low + high) / 2], half_sizes=[(high - low) / 2])
                rr.log("scene/workspace", box, static=True)
                for name, pose in (("base", np.eye(4)), ("camera", transform)):
                    axes = rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3], axis_length=0.15)
                    rr.log("scene/" + name, axes, static=True)
            if mode == "processed":
                if processor is None:
                    processor = PointCloudProcessor(snapshot, runtime.pointcloud, runtime.load_pointcloud_plane())
                points = processor.process_projected(proj, rgb)
            else:
                pixels, colors = proj.color_samples(rgb, frame["depth"] > 0)
                base = snapshot.T_xarm_base_from_depth
                xyz = projector.rays.reshape(-1, 3)[pixels] * proj.native_m.ravel()[pixels, None]
                points = np.column_stack((xyz @ base[:3, :3].T + base[:3, 3], colors))
            rr.log("scene/cloud", rr.Points3D(points[:, :3], colors=points[:, 3:6]))


if __name__ == "__main__":
    with ConfigParser("连接 RealSense 预览图像和点云").options() as (cfg, _):
        preview(cfg)
