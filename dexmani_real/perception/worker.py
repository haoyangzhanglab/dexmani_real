"""每个最新相机序列处理一次，保留原始来源时间。"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, cast

import numpy as np

from dexmani_real.config.perception import PointCloudConfig
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.perception.pointcloud import PointCloudProcessor

if TYPE_CHECKING:
    from dexmani_real.ipc.ring import SharedRing
    from dexmani_real.ipc.sensors import SensorChannels

IDLE_POLL_S = 0.001


def run_pointcloud_worker(
    shared: SensorChannels,
    pointcloud: PointCloudConfig,
    camera: CameraSnapshot,
    table_plane_abcd: tuple[float, float, float, float] | None,
) -> None:
    processor = PointCloudProcessor(
        depth_scale_m=camera.depth_scale_m,
        intrinsics=camera.color,
        T_xarm_base_from_color=camera.T_xarm_base_from_color,
        table_plane_abcd=table_plane_abcd,
        config=pointcloud,
    )
    last_camera_sequence = 0
    # 会话仅在相机和点云通道均已分配时启动本进程。
    camera_ring = cast("SharedRing", shared.camera_ring)
    pointcloud_ring = cast("SharedRing", shared.pointcloud_ring)
    publish_rgb = "rgb" in pointcloud_ring.field_names

    empty_cloud = np.full((pointcloud.num_points, 6), np.nan, dtype=np.float32)
    while shared.is_running.value:
        if camera_ring.latest_sequence <= last_camera_sequence:
            time.sleep(IDLE_POLL_S)
            continue
        result = camera_ring.read()
        if result is None or result[1] <= last_camera_sequence:
            # 复制竞争可能返回上一份完整快照，不重复处理同一来源帧。
            time.sleep(IDLE_POLL_S)
            continue
        data, camera_sequence = result
        last_camera_sequence = camera_sequence

        cloud = processor.process(data["depth"], data["rgb"])
        valid = len(cloud) > 0
        pointcloud_ring.write(
            source_camera_sequence=camera_sequence,
            timestamp_ns=data["timestamp_ns"],
            valid=valid,
            point_cloud=cloud if valid else empty_cloud,
            **({"rgb": data["rgb"]} if publish_rgb else {}),
        )
