"""按需读取传感器快照，保留各来源时间与相机帧对应关系。"""

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from dexmani_real.robot.state import RobotState
from dexmani_real.robot.xhand.feedback import tactile_validity
from dexmani_real.sensors.streams import read_camera_frame
from dexmani_real.utils.timing import sample_is_fresh

_RECOVERABLE_HOI_ISSUES = frozenset({"hoi_unavailable", "hoi_stale"})
_HOI_METADATA_FIELDS = ("episode_id", "timestamp_ns", "source_camera_sequence")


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
        cloud = _read_hoi(channels, fields=("object_pointcloud",) if include_visual_payloads else ())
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
        camera = read_camera_frame(channels, fields=camera_fields)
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
        issues.extend(_hoi_issues(row.cloud, runtime, now))
    if needs.cloud_field == "point_cloud":
        if row.cloud is None:
            issues.append("pointcloud_unavailable")
        elif not row.cloud["valid"]:
            issues.append("pointcloud_invalid")
        elif not sample_is_fresh(row.cloud["timestamp_ns"], runtime.camera.max_frame_age_s, now):
            issues.append("pointcloud_stale")
    elif needs.camera_fields:
        if row.camera is None:
            issues.append("camera_source_unavailable")
        elif not sample_is_fresh(row.camera["timestamp_ns"], runtime.camera.max_frame_age_s, now):
            issues.append("camera_source_stale")
    if needs.vr:
        if row.vr is None:
            issues.append("vr_unavailable")
        elif not sample_is_fresh(row.vr["recv_ts_ns"], runtime.teleop.vr_stale_threshold_s, now):
            issues.append("vr_stale")
    return issues


def _read_hoi(channels, *, fields=()):
    """完整观测与状态读取共用请求边界；请求由父控制流程独占写入。"""
    request = channels.hoi_request.read()
    if request is None or int(request[0]["episode_id"]) == 0:
        return None
    result = channels.hoi_ring.read(fields=(*_HOI_METADATA_FIELDS, *fields))
    if result is None:
        return None
    data, _ = result
    command, _ = request
    if (
        data["episode_id"] != command["episode_id"]
        or data["timestamp_ns"] <= command["after_ns"]
        or data["source_camera_sequence"] <= command["after_sequence"]
    ):
        return None
    return data


def _hoi_issues(hoi, runtime, now_ns):
    if hoi is None:
        return ["hoi_unavailable"]
    if not sample_is_fresh(hoi["timestamp_ns"], runtime.execution.hoi_max_age_s, now_ns):
        return ["hoi_stale"]
    return []


def check_hoi_status(channels, runtime) -> list[str]:
    """仅读取当前请求及 HOI 元数据，不读取机器人、点云或图像。"""
    hoi = _read_hoi(channels)
    return _hoi_issues(hoi, runtime, time.monotonic_ns())


def is_recoverable_hoi_failure(issues: Sequence[str]) -> bool:
    """只有非空且完全由 HOI 恢复问题组成的列表可以暂停重试。"""
    return bool(issues) and all(issue in _RECOVERABLE_HOI_ISSUES for issue in issues)
