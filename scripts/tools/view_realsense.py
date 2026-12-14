"""预览 RealSense RGB-D，按 P 开关点云、S 切换 raw/processed。"""

from __future__ import annotations

import argparse
from contextlib import closing
from functools import cached_property
from typing import cast

import numpy as np

from dexmani_real.calibration.camera.extrinsics import load_camera_extrinsics
from dexmani_real.calibration.table_plane import load_table_plane
from dexmani_real.config.real import load_config
from dexmani_real.geometry.camera import CameraSnapshot, depth_points_in_base
from dexmani_real.perception.pointcloud import DEPTH_RANGE_M, PointCloudProcessor
from dexmani_real.sensor.realsense import RealSenseCamera
from dexmani_real.utils.log import configure_logging
from dexmani_real.visualization.image import ImageViewer, rgbd_panel
from dexmani_real.visualization.pointcloud import PointCloudViewer


class RealSenseViewer:
    """一次预览共用同一条相机流，首次打开点云时才读取对应标定。"""

    def __init__(self, camera: RealSenseCamera, runtime, args):
        self.camera = camera
        self.runtime = runtime
        self.args = args

    @cached_property
    def base_from_color(self) -> np.ndarray:
        self.runtime.pointcloud.validate()
        return cast(np.ndarray, load_camera_extrinsics(self.camera.active_serial, self.args.camera_calibration))

    @cached_property
    def processor(self) -> PointCloudProcessor:
        config = self.runtime.pointcloud
        camera = self.camera
        snapshot = CameraSnapshot(camera.active_serial, camera.color_intrinsics, camera.depth_scale_m, self.base_from_color)
        plane = load_table_plane(self.runtime.environment.table_plane_path) if config.remove_table else None
        return PointCloudProcessor(snapshot, config, plane)

    def capture(self, image_viewer: ImageViewer) -> None:
        print("P=开关点云 S=切换 raw/processed Q/Esc=退出；关闭点云窗口后 RGB-D 预览继续。")
        cloud_enabled = self.args.cloud is not None
        mode = self.args.cloud or "processed"
        cloud_viewer = None
        depth_scale_m = cast(float, self.camera.depth_scale_m)
        try:
            while True:
                events = image_viewer.poll_events()
                if "closed" in events:
                    return
                if cloud_viewer is not None:
                    cloud_events = cloud_viewer.poll_events()
                    if "closed" in cloud_events:
                        cloud_viewer = None
                        cloud_enabled = False
                    events.extend(key for key in cloud_events if key != "closed")
                if any(key in {"q", "esc"} for key in events):
                    return
                for key in events:
                    if key == "p":
                        cloud_enabled = not cloud_enabled
                    elif key == "s":
                        mode = "raw" if mode == "processed" else "processed"
                    else:
                        continue
                    print(f"Point cloud: {'on' if cloud_enabled else 'off'}, mode={mode}")
                if not cloud_enabled and cloud_viewer is not None:
                    cloud_viewer.close()
                    cloud_viewer = None
                if cloud_enabled and cloud_viewer is None:
                    cloud_viewer = PointCloudViewer(
                        workspace=self.runtime.pointcloud.workspace,
                        base_from_color=self.base_from_color, keys="ps",
                        title="RealSense Point Cloud | P=cloud S=raw/processed Q/Esc=quit",
                    )
                frame = self.camera.read()
                if frame is None:
                    continue
                depth = cast(np.ndarray, frame.depth)
                depth_m = depth.astype(np.float32) * depth_scale_m
                if cloud_viewer is not None:
                    if mode == "processed":
                        cloud = self.processor.process(depth, frame.rgb)
                    else:
                        xyz, rows, columns = depth_points_in_base(
                            depth_m, depth > 0, self.camera.color_intrinsics, self.base_from_color,
                        )
                        rgb = frame.rgb[rows, columns].astype(np.float32) / 255.0
                        cloud = np.column_stack((xyz, rgb))
                    cloud_viewer.update(cloud)
                image_viewer.show(rgbd_panel(frame.rgb, depth_m, depth_range_m=DEPTH_RANGE_M))
        finally:
            if cloud_viewer is not None:
                cloud_viewer.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Trusted Python experiment file exporting CONFIG: RealConfig")
    parser.add_argument("--camera-calibration")
    parser.add_argument("--cloud", choices=("raw", "processed"), help="启动时打开点云并指定初始类型；P 开关，S 切换")
    args = parser.parse_args(argv)
    runtime = load_config(path=args.config)
    runtime.camera.validate()
    configure_logging()
    # 预览沿用相机的曝光优先级。
    camera = RealSenseCamera(runtime.camera, depth_enabled=True, auto_exposure_priority=None)
    with camera.stream(), closing(ImageViewer("RealSense RGB-D | P=cloud S=raw/processed Q/Esc=quit")) as viewer:
        print(f"Connected: {camera.active_serial}")
        RealSenseViewer(camera, runtime, args).capture(viewer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
