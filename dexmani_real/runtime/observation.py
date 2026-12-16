"""按需读取传感器快照，保留各来源时间与相机帧对应关系。"""

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from dexmani_real.devices.hand.feedback import tactile_validity
from dexmani_real.devices.state import RobotState
from dexmani_real.utils.timing import sample_is_fresh


@dataclass(frozen=True)
class ObservationNeeds:
    camera_fields: tuple[str, ...] = ()
    cloud_field: Literal["point_cloud", "object_pointcloud"] | None = None
    vr: bool = False
    required_tactile: tuple[str, ...] = ()

    @property
    def hoi(self) -> bool:
        return self.cloud_field == "object_pointcloud"


RAW_CAMERA_FIELDS = ("rgb", "depth")
VR_NEEDS = ObservationNeeds(vr=True)
VR_RECORDING_NEEDS = ObservationNeeds(camera_fields=RAW_CAMERA_FIELDS, vr=True)


@dataclass(frozen=True)
class Observation(RobotState):
    """在一次设备快照上附加本拍所需的传感器输入和观测时钟。"""

    camera: dict | None
    vr: dict | None
    cloud: dict | None  # 场景或物体点云包，始终保留派生数据的相机来源时间和序号。
    observation_timestamp_ns: int
    control_timestamp_ns: int


def read_observation(channels, robot, *, needs: ObservationNeeds, include_visual_payloads=True) -> Observation:
    """按需读取快照；就绪检查可只读取视觉来源元数据。"""
    control_ns = time.monotonic_ns()
    state = robot.read_state()
    camera_fields = needs.camera_fields if include_visual_payloads else ()
    camera = cloud = None
    if needs.hoi:
        cloud = channels.read_hoi(include_points=include_visual_payloads)
    if needs.cloud_field == "point_cloud":
        fields = ("point_cloud", *camera_fields) if include_visual_payloads else ()
        cloud_source = channels.pointcloud
        # 复制竞争退回的旧快照不能代表已发布的新处理状态。
        result = cloud_source.read(
            fields=("valid", "timestamp_ns", "source_camera_sequence", *fields),
            minimum_sequence=cloud_source.latest_sequence,
        )
        if result is not None:
            cloud, _ = result
            if needs.camera_fields:
                camera = {
                    "timestamp_ns": int(cloud["timestamp_ns"]),
                    "sequence_id": int(cloud["source_camera_sequence"]),
                    **{name: cloud[name] for name in camera_fields},
                }
    elif needs.camera_fields:
        camera = channels.read_camera(fields=camera_fields)
    vr = None
    if needs.vr and (packet := channels.vr.read()) is not None:
        vr, sequence = packet
        vr["sequence_id"] = sequence
    return Observation(
        arm=state.arm,
        hand=state.hand,
        camera=camera,
        vr=vr,
        cloud=cloud,
        observation_timestamp_ns=time.monotonic_ns(),
        control_timestamp_ns=control_ns,
    )


def initial_joint_issue(row: Observation, robot, after_ns: int | None) -> str | None:
    """启动录制后需要新关节样本，手部 CRC 或未确认写入也必须已恢复。"""
    if not row.sampled_since(after_ns, hand_enabled=robot.hand_config.enabled) or robot.hand_feedback_pending:
        return "initial_joint_feedback_unavailable"
    return None


def _source_issue(name, packet, max_age_s, now_ns, *, clock="timestamp_ns") -> str | None:
    if packet is None:
        return f"{name}_unavailable"
    if not sample_is_fresh(packet[clock], max_age_s, now_ns):
        return f"{name}_stale"
    return None


def hoi_unavailable(channels, runtime) -> bool:
    """控制拍之间只读跟踪元数据，读取后再核对时效。"""
    return _source_issue("hoi", channels.read_hoi(), runtime.execution.hoi_max_age_s, time.monotonic_ns()) is not None


def camera_issue(camera: dict | None, config, *, now_ns: int) -> str | None:
    return _source_issue("camera_source", camera, config.max_frame_age_s, now_ns)


def vr_issue(row: Observation, runtime, *, epoch: int, now_ns: int) -> str | None:
    if row.vr is not None and row.vr["connection_epoch"] != epoch:
        return "vr_waiting_for_current_connection"
    return _source_issue("vr", row.vr, runtime.teleop.vr_stale_threshold_s, now_ns, clock="recv_ts_ns")


def observation_issue(row: Observation, runtime, needs: ObservationNeeds, *, vr_epoch=None, now_ns=None) -> str | None:
    """用同一时刻检查整帧。先报告关节和必需来源故障，最后判断可恢复的 VR 或 HOI 中断。"""
    now = time.monotonic_ns() if now_ns is None else now_ns
    if issue := row.feedback_issue(runtime.arm, runtime.hand, now_ns=now):
        return issue
    for channel in needs.required_tactile:
        valid = tactile_validity(row.hand, channel, max_age_s=runtime.hand.tactile_max_age_s, now_ns=now)
        if not valid.all():
            return f"hand_tactile_{channel}_unavailable_or_stale: fingers={np.flatnonzero(~valid).tolist()}"
    if needs.cloud_field == "point_cloud":
        # 场景点云与 RGB 同帧。HOI 则可能使用旧场景，须独立核对当前 RGB。
        if row.cloud is not None and not row.cloud["valid"]:
            return "pointcloud_invalid"
        if issue := _source_issue("pointcloud", row.cloud, runtime.camera.max_frame_age_s, now):
            return issue
    elif needs.camera_fields and (issue := camera_issue(row.camera, runtime.camera, now_ns=now)):
        return issue
    if needs.vr and (issue := vr_issue(row, runtime, epoch=vr_epoch, now_ns=now)):
        return issue
    if needs.hoi:
        return _source_issue("hoi", row.cloud, runtime.execution.hoi_max_age_s, now)
    return None
