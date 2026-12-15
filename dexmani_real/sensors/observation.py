"""按需读取传感器快照，保留各来源时间与相机帧对应关系。"""

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from dexmani_real.robot.state import RobotState
from dexmani_real.robot.xhand.feedback import tactile_validity
from dexmani_real.utils.timing import sample_is_fresh

_RECOVERABLE_HOI_ISSUES = frozenset({"hoi_unavailable", "hoi_stale"})


@dataclass(frozen=True)
class ObservationNeeds:
    camera_fields: tuple[str, ...] = ()
    cloud_field: Literal["point_cloud", "object_pointcloud"] | None = None
    vr: bool = False
    required_tactile: tuple[str, ...] = ()

    @property
    def hoi(self) -> bool:
        return self.cloud_field == "object_pointcloud"


RAW_RECORDING_NEEDS = ObservationNeeds(camera_fields=("rgb", "depth"))
VR_NEEDS = ObservationNeeds(vr=True)
VR_RECORDING_NEEDS = replace(RAW_RECORDING_NEEDS, vr=True)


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
        ring = channels.pointcloud_ring
        # 复制竞争退回的旧快照不能代表已发布的新处理状态。
        result = ring.read(
            fields=("valid", "timestamp_ns", "source_camera_sequence", *fields), minimum_sequence=ring.latest_sequence
        )
        if result is not None:
            cloud, _ = result
            camera = {
                "timestamp_ns": int(cloud["timestamp_ns"]),
                "ring_sequence": int(cloud["source_camera_sequence"]),
                **{name: cloud[name] for name in camera_fields},
            }
    elif needs.camera_fields:
        camera = channels.read_camera(fields=camera_fields)
    vr = None
    if needs.vr and (packet := channels.vr_ring.read()) is not None:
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


def _source_issues(name, packet, max_age_s, now_ns, *, clock="timestamp_ns"):
    if packet is None:
        return [f"{name}_unavailable"]
    if not sample_is_fresh(packet[clock], max_age_s, now_ns):
        return [f"{name}_stale"]
    return []


def check_observation(row, runtime, needs, *, now_ns=None):
    """模型或录制所需模态，不重复检查关节反馈。"""
    now = time.monotonic_ns() if now_ns is None else now_ns
    issues: list[str] = []
    for channel in needs.required_tactile:
        valid = tactile_validity(row.hand, channel, max_age_s=runtime.hand.tactile_max_age_s, now_ns=now)
        if not valid.all():
            issues.append(f"hand_tactile_{channel}_unavailable_or_stale: fingers={np.flatnonzero(~valid).tolist()}")
    # 场景点云与 RGB 同帧。HOI 缺帧时沿用旧场景，仍须独立核对当前 RGB。
    if needs.hoi:
        issues.extend(_source_issues("hoi", row.cloud, runtime.execution.hoi_max_age_s, now))
    if needs.cloud_field == "point_cloud":
        if row.cloud is not None and not row.cloud["valid"]:
            issues.append("pointcloud_invalid")
        else:
            issues.extend(_source_issues("pointcloud", row.cloud, runtime.camera.max_frame_age_s, now))
    elif needs.camera_fields:
        issues.extend(_source_issues("camera_source", row.camera, runtime.camera.max_frame_age_s, now))
    if needs.vr:
        issues.extend(_source_issues("vr", row.vr, runtime.teleop.vr_stale_threshold_s, now, clock="recv_ts_ns"))
    return issues


def check_hoi_status(channels, runtime) -> list[str]:
    """仅读取当前请求及 HOI 元数据，不读取机器人、点云或图像。"""
    hoi = channels.read_hoi()
    return _source_issues("hoi", hoi, runtime.execution.hoi_max_age_s, time.monotonic_ns())


def is_recoverable_hoi_failure(issues: Sequence[str]) -> bool:
    """只有非空且完全由 HOI 恢复问题组成的列表可以暂停重试。"""
    return bool(issues) and all(issue in _RECOVERABLE_HOI_ISSUES for issue in issues)
