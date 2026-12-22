"""在线点云均保留对应的相机时间和序号。HOI 另保留跟踪请求序号。"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.geometry.camera import CameraSnapshot, DepthProjector
from dexmani_real.paths import PROJECT_DIR
from dexmani_real.perception.alignment import rgbd_in_sync
from dexmani_real.perception.hoi import tracking_frame, transform_task_points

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


def run_hoi_worker(shared, camera: CameraSnapshot, task: HOITrackingTask, fps: int) -> None:
    from cordvip_geometry import SceneTracker

    projector = DepthProjector(camera)
    period = round(1e9 / fps)
    names = task.template["object_names"].tolist()
    active_request = last_sequence = 0
    initialize = True
    tracker = SceneTracker(task.mesh_paths, workspace=PROJECT_DIR, config=task.config)
    shared.hoi_ready.value = True
    while shared.is_running.value:
        request = shared.hoi_request.latest()
        if request is None or not request[0]["active"]:
            time.sleep(0.005)
            continue
        command, request_sequence = request
        if request_sequence != active_request:
            active_request = request_sequence
            initialize = True
            last_sequence = command["after_sequence"]
        result = shared.camera.latest(minimum_sequence=last_sequence + 1)
        if result is None:
            time.sleep(0.001)
            continue
        data, last_sequence = result
        if data["timestamp_ns"] <= command["after_ns"] or not rgbd_in_sync(data, period):
            continue
        frame = tracking_frame(projector, data, source_sequence=last_sequence)
        scene = tracker.initialize(frame, task.prompts) if initialize else tracker.track(frame)
        initialize = False
        if len(scene.poses) != len(names):
            # 保留同一请求的有效发布，由读取端按其原始时间戳判断时效。
            continue
        poses = [scene.poses[name] for name in names]
        points = transform_task_points(task.template, poses, camera.T_xarm_base_from_color)
        # 在途旧结果保留原请求标记，由读取端统一隔离已结束的 episode。
        shared.publish_cloud(result, request_sequence=request_sequence, object_pointcloud=points)
