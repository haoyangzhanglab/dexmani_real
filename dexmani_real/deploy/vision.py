"""在线点云均保留对应的相机时间和序号。HOI 另保留跟踪请求序号。"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.configs.perception import PointCloudConfig
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.paths import PROJECT_DIR
from dexmani_real.perception.hoi import transform_task_points
from dexmani_real.perception.pointcloud import PointCloudProcessor

if TYPE_CHECKING:
    from cordvip_geometry import TrackingConfig


@dataclass(frozen=True)
class HOITrackingTask:
    """固定本次评估加载的模板、网格顺序和跟踪参数，子进程直接使用预检结果。"""

    directory: Path
    template: Mapping[str, np.ndarray]
    mesh_paths: dict[str, Path]
    prompts: dict[str, str]
    config: TrackingConfig


def run_pointcloud_worker(
    shared,
    pointcloud: PointCloudConfig,
    camera: CameraSnapshot,
    table_plane_abcd: tuple[float, float, float, float] | None,
) -> None:
    processor = PointCloudProcessor(camera, pointcloud, table_plane_abcd)
    camera_sequence = 0
    publish_rgb = "rgb" in shared.pointcloud.field_names

    empty_cloud = np.full((pointcloud.num_points, 6), np.nan, dtype=np.float32)
    while shared.is_running.value:
        result = shared.camera.read(minimum_sequence=camera_sequence + 1)
        if result is None:
            time.sleep(0.001)
            continue
        data, camera_sequence = result

        cloud = processor.process(data["depth"], data["rgb"])
        valid = len(cloud) > 0
        shared.pointcloud.write(
            source_camera_sequence=camera_sequence,
            timestamp_ns=data["timestamp_ns"],
            valid=valid,
            point_cloud=cloud if valid else empty_cloud,
            **({"rgb": data["rgb"]} if publish_rgb else {}),
        )


def run_hoi_worker(shared, camera: CameraSnapshot, task: HOITrackingTask) -> None:
    from cordvip_geometry import RGBDFrame, SceneTracker

    names = task.template["object_names"].tolist()
    active_request = last_sequence = 0
    initialize = True
    tracker = SceneTracker(task.mesh_paths, workspace=PROJECT_DIR, config=task.config)
    shared.hoi_ready.value = True
    while shared.is_running.value:
        request = shared.hoi_request.read()
        if request is None or not request[0]["active"]:
            time.sleep(0.005)
            continue
        command, request_sequence = request
        if request_sequence != active_request:
            active_request = request_sequence
            initialize = True
            last_sequence = int(command["after_sequence"])
        result = shared.camera.read(minimum_sequence=last_sequence + 1)
        if result is None:
            time.sleep(0.001)
            continue
        data, last_sequence = result
        if int(data["timestamp_ns"]) <= int(command["after_ns"]):
            continue
        # 共享快照只读。跟踪器用 torch.as_tensor 接管 RGB，需要独立可写的数组。
        data["rgb"] = data["rgb"].copy()
        frame = RGBDFrame.from_camera(camera, data, source_sequence=last_sequence)
        scene = tracker.initialize(frame, task.prompts) if initialize else tracker.track(frame)
        initialize = False
        if len(scene.poses) != len(names):
            # 保留同一请求的有效发布，由读取端按其原始时间戳判断时效。
            continue
        poses = [scene.poses[name] for name in names]
        points = transform_task_points(task.template, poses, camera.T_xarm_base_from_color)
        # 在途旧结果保留原请求标记，由读取端统一隔离已结束的 episode。
        shared.hoi.write(
            request_sequence=request_sequence,
            timestamp_ns=data["timestamp_ns"],
            source_camera_sequence=last_sequence,
            object_pointcloud=points,
        )
