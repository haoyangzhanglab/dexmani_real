"""RealSense 图像预览与基座系点云显示。窗口由创建它的预览流程关闭。"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from dexmani_real.geometry.calibration import load_camera_transforms
from dexmani_real.geometry.camera import CameraSnapshot, DepthProjector, pinhole_rgb
from dexmani_real.observations.point_cloud import PointCloudProcessor
from dexmani_real.ui.image import ImageViewer, rgbd_panel
from dexmani_real.ui.pointcloud import PointCloudViewer

if TYPE_CHECKING:
    from dexmani_real.cameras.realsense import RealSenseCamera
    from dexmani_real.configs.real import RealConfig


class RealSenseViewer:
    """一次预览共用同一条相机流，首次打开点云时才读取对应标定。"""

    def __init__(
        self,
        camera: RealSenseCamera,
        runtime: RealConfig,
        *,
        calibration_path: str | Path | None,
        cloud: Literal["raw", "processed"] | None,
    ):
        self.camera = camera
        self.runtime = runtime
        self.calibration_path = calibration_path
        self.show_cloud_on_start = cloud is not None
        self.cloud_viewer: PointCloudViewer | None = None
        self.mode = cloud or "processed"

    @cached_property
    def base_from_color(self) -> np.ndarray:
        self.runtime.pointcloud.validate()
        extrinsics = load_camera_transforms(self.calibration_path)
        return cast(np.ndarray, extrinsics(self.camera.active_serial))

    @cached_property
    def snapshot(self) -> CameraSnapshot:
        return self.camera.snapshot(self.base_from_color)

    @cached_property
    def processor(self) -> PointCloudProcessor:
        return PointCloudProcessor(self.snapshot, self.runtime.pointcloud, self.runtime.load_pointcloud_plane())

    def _update_windows(self, image_viewer: ImageViewer) -> bool:
        events = image_viewer.poll_events()
        if "closed" in events:
            return False
        if self.cloud_viewer is not None:
            cloud_events = self.cloud_viewer.poll_events()
            if "closed" in cloud_events:
                self.cloud_viewer = None
            events.extend(cloud_events)
        if "q" in events or "esc" in events:
            return False
        for key in events:
            if key == "p":
                self._toggle_cloud()
            elif key == "s":
                self.mode = "raw" if self.mode == "processed" else "processed"
            else:
                continue
            print(f"Point cloud: {'on' if self.cloud_viewer else 'off'}, mode={self.mode}")
        return True

    def _toggle_cloud(self) -> None:
        if self.cloud_viewer is not None:
            self.cloud_viewer.close()
            self.cloud_viewer = None
            return
        self.cloud_viewer = PointCloudViewer(
            workspace=self.runtime.pointcloud.workspace, base_from_color=self.base_from_color
        )

    def capture(self, image_viewer: ImageViewer) -> None:
        print("P=开关点云 S=切换 raw/processed Q/Esc=退出；关闭点云窗口后 RGB-D 预览继续。")
        projector = DepthProjector(self.camera.snapshot())
        try:
            if self.show_cloud_on_start:
                self._toggle_cloud()
            while self._update_windows(image_viewer):
                frame = self.camera.read()
                if frame is None:
                    continue
                depth = cast(np.ndarray, frame.depth)
                projection = projector.project(depth)
                rectified = pinhole_rgb(frame.rgb, projector.maps)
                if self.cloud_viewer is not None:
                    if self.mode == "processed":
                        cloud = self.processor.process_projected(projection, rectified)
                    else:
                        pixels, rgb = projection.color_samples(rectified, depth > 0)
                        transform = self.snapshot.T_xarm_base_from_depth
                        points = projector.rays.reshape(-1, 3)[pixels] * projection.native_m.ravel()[pixels, None]
                        xyz = points @ transform[:3, :3].T + transform[:3, 3]
                        cloud = np.column_stack((xyz, rgb))
                    self.cloud_viewer.update(cloud)
                image_viewer.show(
                    rgbd_panel(
                        rectified, projection.color_z_m, depth_range_m=self.runtime.pointcloud.filter.depth_range_m
                    )
                )
        finally:
            if self.cloud_viewer is not None:
                self.cloud_viewer.close()
                self.cloud_viewer = None
