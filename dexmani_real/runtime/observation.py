"""按需读取传感器快照，保留各来源时间与相机帧对应关系。"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.ipc.sensors import read_camera_frame
from dexmani_real.robot.xhand.feedback import expire_tactile, tactile_validity
from dexmani_real.utils.timing import sample_is_fresh

if TYPE_CHECKING:
    from dexmani_real.robot.system import RobotState

_RECOVERABLE_HOI_ISSUES = frozenset({
    "hoi_unavailable",
    "hoi_stale",
})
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
class Observation:
    arm: np.ndarray
    hand: np.ndarray | None
    camera: dict | None
    vr: dict | None
    point_cloud: np.ndarray | None  # 场景或物体点云，由 needs.cloud_field 指定。
    observation_timestamp_ns: int
    control_timestamp_ns: int
    pointcloud_valid: bool | None = None


def read_observation(
    channels, robot, *, needs: ObservationNeeds,
    include_visual_payloads=True,
) -> Observation:
    """按需读取快照；就绪检查可只读取视觉来源元数据。"""
    control_ns = time.monotonic_ns()
    state = robot.read_state()
    camera_fields = needs.camera_fields if include_visual_payloads else ()
    camera = cloud = valid = None
    if needs.cloud_field:
        fields = (needs.cloud_field, *camera_fields) if include_visual_payloads else ()
        if needs.hoi:
            source = _read_hoi(channels, fields=fields)
        else:
            ring = channels.pointcloud_ring
            latest = ring.latest_sequence
            result = ring.read(fields=("valid", "timestamp_ns", "source_camera_sequence", *fields))
            # 复制竞争退回的旧快照不能代表已发布的新处理状态。
            source = result[0] if result is not None and result[1] >= latest else None
        if source is not None:
            valid = needs.hoi or bool(source["valid"])
            if valid and include_visual_payloads:
                cloud = source[needs.cloud_field]
            camera = {
                "timestamp_ns": int(source["timestamp_ns"]),
                "ring_sequence": int(source["source_camera_sequence"]),
                **{name: source[name] for name in camera_fields},
            }
    elif needs.camera_fields:
        camera = read_camera_frame(channels, fields=camera_fields)
    vr = None
    if needs.vr and (packet := channels.vr_ring.read()) is not None:
        vr, sequence = packet
        vr["sequence_id"] = sequence
    observed_ns = time.monotonic_ns()
    hand = expire_tactile(state.hand, max_age_s=robot.hand_config.tactile_max_age_s, now_ns=observed_ns)
    return Observation(
        arm=state.arm,
        hand=hand,
        camera=camera,
        vr=vr,
        pointcloud_valid=valid,
        point_cloud=cloud,
        observation_timestamp_ns=observed_ns,
        control_timestamp_ns=control_ns,
    )


def joints_sampled_since(row: RobotState | Observation, after_ns: int | None, *, hand_enabled: bool) -> bool:
    """检查启用的臂手关节反馈是否已在指定时刻之后采样。"""
    return after_ns is None or (
        int(row.arm["timestamp_ns"][0]) >= after_ns
        and (not hand_enabled or row.hand is not None and int(row.hand["timestamp_ns"][0]) >= after_ns)
    )


def initial_joint_issue(row: Observation, robot, after_ns: int | None) -> str | None:
    """启动录制后需要新关节样本，手部 CRC 或未确认写入也必须已恢复。"""
    if not joints_sampled_since(row, after_ns, hand_enabled=robot.hand_config.enabled) or robot.hand_feedback_pending:
        return "initial_joint_feedback_unavailable"
    return None


def arm_at_standstill(row: RobotState | Observation, runtime) -> bool:
    return bool(np.max(np.abs(row.arm["qvel"][0])) <= runtime.arm.standstill_velocity_tolerance_rad_s)


def arm_feedback_fresh(row: RobotState | Observation, runtime, now_ns: int) -> bool:
    return sample_is_fresh(row.arm["timestamp_ns"][0], runtime.arm.feedback_max_age_s, now_ns)


def check_device_feedback(row, runtime, *, now_ns=None):
    """设备事实；长计算后使用新的当前时间重新检查。"""
    now = time.monotonic_ns() if now_ns is None else now_ns
    issues = []
    if not arm_feedback_fresh(row, runtime, now):
        issues.append("arm_feedback_stale")
    if runtime.hand.enabled:
        if row.hand is None:
            issues.append("hand_feedback_unavailable")
        elif not sample_is_fresh(row.hand["timestamp_ns"][0], runtime.hand.feedback_max_age_s, now):
            issues.append("hand_timestamp_ns_unavailable_or_stale")
    return issues


def check_observation(row, runtime, needs, *, now_ns=None):
    """模型或录制所需模态，不重复检查关节反馈。"""
    now = time.monotonic_ns() if now_ns is None else now_ns
    issues: list[str] = []
    for channel in needs.required_tactile:
        valid = tactile_validity(row.hand, channel, max_age_s=runtime.hand.tactile_max_age_s, now_ns=now)
        if not valid.all():
            issues.append(f"hand_tactile_{channel}_unavailable_or_stale: fingers={np.flatnonzero(~valid).tolist()}")
    # 派生图像与对应的点云或 HOI 观测共用来源时间。
    if needs.hoi:
        issues.extend(_hoi_issues(row.camera, runtime, now))
    elif needs.cloud_field:
        if row.pointcloud_valid is None:
            issues.append("pointcloud_unavailable")
        elif not row.pointcloud_valid:
            issues.append("pointcloud_invalid")
        elif not sample_is_fresh(row.camera["timestamp_ns"], runtime.camera.max_frame_age_s, now):
            issues.append("pointcloud_stale")
    elif needs.camera_fields:
        if row.camera is None:
            issues.append("camera_source_unavailable")
        elif not sample_is_fresh(row.camera["timestamp_ns"], runtime.camera.max_frame_age_s, now):
            issues.append("camera_source_stale")
    if needs.vr:
        if row.vr is None:
            issues.append("vr_unavailable")
        else:
            stamp = int(row.vr["recv_ts_ns"])
            age = runtime.teleop.vr_stale_threshold_s
            if not sample_is_fresh(stamp, age, now):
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
    if (data["episode_id"] != command["episode_id"]
            or data["timestamp_ns"] <= command["after_ns"]
            or data["source_camera_sequence"] <= command["after_sequence"]):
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
