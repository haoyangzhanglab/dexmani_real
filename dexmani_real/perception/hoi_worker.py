"""从 Camera Ring 生成物体点云，每个新请求独立初始化跟踪。"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING

from dexmani_real import PROJECT_DIR
from dexmani_real.perception.hoi import transform_task_points

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from cordvip_geometry import TrackingConfig

    from dexmani_real.geometry.camera import CameraSnapshot

logger = logging.getLogger(__name__)


def run_hoi_worker(
    shared,
    camera: CameraSnapshot,
    template: Mapping[str, np.ndarray],
    mesh_paths: dict[str, Path],
    prompts: dict[str, str],
    tracking_config: TrackingConfig,
) -> None:
    from cordvip_geometry import RGBDFrame, SceneTracker

    names = template["object_names"].tolist()
    active_request = last_sequence = 0
    initialize = True
    tracker = SceneTracker(mesh_paths, workspace=PROJECT_DIR, config=tracking_config)
    shared.hoi_ready.value = True
    while shared.is_running.value:
        request = shared.hoi_request.read()
        if request is None or not request[0]["episode_id"]:
            time.sleep(0.005)
            continue
        command, request_sequence = request
        if request_sequence != active_request:
            active_request = request_sequence
            initialize = True
            last_sequence = int(command["after_sequence"])
        camera_result = shared.camera_ring.read(minimum_sequence=last_sequence + 1)
        if camera_result is None:
            time.sleep(0.001)
            continue
        data, sequence = camera_result
        last_sequence = sequence
        if int(data["timestamp_ns"]) <= int(command["after_ns"]):
            continue
        frame = RGBDFrame.from_camera(camera, data, source_sequence=sequence)
        scene = tracker.initialize(frame, prompts) if initialize else tracker.track(frame)
        initialize = False
        if len(scene.poses) != len(names):
            logger.debug(
                "HOI Episode %d 当前帧无效：%s；继续处理后续帧。",
                command["episode_id"], scene.failures,
            )
            # 保留同一请求的有效发布，由读取端按其原始时间戳判断时效。
            continue
        poses = [scene.poses[name] for name in names]
        points = transform_task_points(template, poses, camera.T_xarm_base_from_color)
        # 在途旧结果保留原请求标记，由读取端统一隔离已结束的 episode。
        shared.hoi_ring.write(
            episode_id=command["episode_id"],
            timestamp_ns=data["timestamp_ns"],
            source_camera_sequence=sequence,
            object_pointcloud=points,
        )
