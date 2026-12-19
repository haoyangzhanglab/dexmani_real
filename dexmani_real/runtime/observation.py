"""控制拍快照、VR 采样与各来源共用的时效检查。"""

import time
from dataclasses import dataclass

from dexmani_real.devices.state import RobotState
from dexmani_real.utils.timing import sample_is_fresh

RAW_CAMERA_FIELDS = ("rgb", "depth")


@dataclass(frozen=True, slots=True)
class Observation(RobotState):
    """control 是本拍开始，observation 是读取完成。传感器各自保留原始时间。"""

    camera: dict | None
    vr: dict | None
    cloud: dict | None
    observation_timestamp_ns: int
    control_timestamp_ns: int

    @classmethod
    def from_state(cls, state: RobotState, control_ns: int, observed_ns: int, *, camera=None, vr=None, cloud=None):
        return cls(state.arm, state.hand, camera, vr, cloud, observed_ns, control_ns)


def read_vr_observation(channels, robot, *, include_payloads: bool, deadline_ns: int | None = None) -> Observation:
    """示教和 DAgger 共用同一拍臂手、录制相机和 VR 输入。"""
    control_ns = time.monotonic_ns()
    state = robot.read_state(deadline_ns=deadline_ns)
    camera = None
    if channels.camera is not None:
        camera = channels.read_camera(fields=RAW_CAMERA_FIELDS if include_payloads else ())
    packet = channels.vr.read()
    vr = packet[0] if packet is not None else None
    return Observation.from_state(state, control_ns, time.monotonic_ns(), camera=camera, vr=vr)


def initial_joint_issue(row: Observation, robot, after_ns: int | None) -> str | None:
    """启动录制后需要新关节样本，手部读写中断也必须已恢复。"""
    if not row.sampled_since(after_ns, hand_enabled=robot.hand_config.enabled) or (
        robot.hand is not None and (row.hand is None or int(row.hand["timestamp_ns"][0]) <= robot.hand.strict_after_ns)
    ):
        return "initial_joint_feedback_unavailable"
    return None


def source_issue(name, packet, max_age_s, now_ns, *, clock="timestamp_ns") -> str | None:
    if packet is None:
        return f"{name}_unavailable"
    if not sample_is_fresh(packet[clock], max_age_s, now_ns):
        return f"{name}_stale"
    return None


def camera_issue(camera: dict | None, config, *, now_ns: int) -> str | None:
    return source_issue("camera_source", camera, config.max_frame_age_s, now_ns)


def vr_issue(row: Observation, config, *, epoch: int, now_ns: int) -> str | None:
    if row.vr is not None and row.vr["connection_epoch"] != epoch:
        return "vr_waiting_for_current_connection"
    return source_issue("vr", row.vr, config.vr_stale_threshold_s, now_ns, clock="recv_ts_ns")
