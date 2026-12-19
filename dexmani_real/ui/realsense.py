"""RealSense 图像预览与基座系点云显示。窗口由创建它的预览流程关闭。"""

from functools import cached_property
from pathlib import Path
from typing import Literal, cast

import numpy as np

from dexmani_real.configs.calibration_io import load_camera_transforms
from dexmani_real.configs.real import RealConfig
from dexmani_real.devices.camera import RealSenseCamera
from dexmani_real.geometry.camera import CameraSnapshot, depth_points_in_base
from dexmani_real.perception.pointcloud import DEPTH_RANGE_M, PointCloudProcessor
from dexmani_real.ui.image import ImageViewer, rgbd_panel
from dexmani_real.ui.pointcloud import PointCloudViewer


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
    def processor(self) -> PointCloudProcessor:
        camera = self.camera
        snapshot = CameraSnapshot(
            camera.active_serial, camera.color_intrinsics, camera.depth_scale_m, self.base_from_color
        )
        return PointCloudProcessor(snapshot, self.runtime.pointcloud, self.runtime.load_pointcloud_plane())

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
        depth_scale_m = cast(float, self.camera.depth_scale_m)
        try:
            if self.show_cloud_on_start:
                self._toggle_cloud()
            while self._update_windows(image_viewer):
                frame = self.camera.read()
                if frame is None:
                    continue
                depth = cast(np.ndarray, frame.depth)
                depth_m = depth.astype(np.float32) * depth_scale_m
                if self.cloud_viewer is not None:
                    if self.mode == "processed":
                        cloud = self.processor.process(depth, frame.rgb)
                    else:
                        xyz, rows, columns = depth_points_in_base(
                            depth_m, depth > 0, self.camera.color_intrinsics, self.base_from_color
                        )
                        rgb = frame.rgb[rows, columns].astype(np.float32) / 255.0
                        cloud = np.column_stack((xyz, rgb))
                    self.cloud_viewer.update(cloud)
                image_viewer.show(rgbd_panel(frame.rgb, depth_m, depth_range_m=DEPTH_RANGE_M))
        finally:
            if self.cloud_viewer is not None:
                self.cloud_viewer.close()
                self.cloud_viewer = None
