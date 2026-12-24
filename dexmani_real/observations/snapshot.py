"""控制拍快照、VR 采样与各来源共用的时效检查。"""

import time
from dataclasses import dataclass

import numpy as np

from dexmani_real.observations.alignment import AlignedObservation
from dexmani_real.robots.state import RobotState
from dexmani_real.utils.timing import sample_is_fresh

STREAMS = ("arm", "hand", "camera", "vr", "cloud")
TICK_DTYPE = np.dtype(
    [
        ("slot", "i8"),
        ("planned_ns", "i8"),
        ("control_ns", "i8"),
        ("cutoff_ns", "i8"),
        ("phase", "S20"),
        ("skip_reason", "S48"),
        ("generation", "i8"),
        *((name + "_sequence", "i8") for name in STREAMS),
        ("control_arm_sequence", "i8"),
        ("control_hand_sequence", "i8"),
        ("camera_floor", "i8"),  # 本段物体跟踪允许引用的最早相机序号
        ("reference_ns", "i8"),
        ("source_ns", "i8"),
        ("image_sequence", "i8"),
    ]
)


def capture_tick(streams, planned_ns=0, phase=""):
    """冻结每路当拍可见的末尾序号，稍后的设备刷新只影响控制检查。"""
    tick = np.zeros((), TICK_DTYPE)
    tick["planned_ns"], tick["phase"] = planned_ns, phase
    tick["control_ns"] = time.monotonic_ns()
    for name, stream in streams.items():
        tick[name + "_sequence"] = stream.latest_sequence
    tick["cutoff_ns"] = time.monotonic_ns()
    return tick


@dataclass(frozen=True, slots=True)
class Observation(RobotState):
    """臂手实测供控制使用。策略的特征输入单独保存在 aligned。"""

    control_timestamp_ns: int
    camera: dict | None = None
    vr: dict | None = None
    cloud: dict | None = None
    aligned: AlignedObservation | None = None
    missing: str | None = None

    def alignment_issue(self) -> str | None:
        """点云或对齐失败优先。计算成功后仍按原始观测的截止时间复核。"""
        if self.missing:
            return self.missing
        assert self.aligned is not None
        return self.aligned.expiry_reason if time.monotonic_ns() >= self.aligned.expires_ns else None


def read_control_state(robot, tick) -> RobotState:
    """记录求解用的实测序号。冻结观测后设备仍可发布更新。"""
    state = robot.read_state()
    if tick is not None:
        tick["control_arm_sequence"] = state.arm["sequence"][0]
        if state.hand is not None:
            tick["control_hand_sequence"] = state.hand["sequence"][0]
    return state


def read_vr_observation(channels, robot, *, tick=None) -> Observation:
    """示教和 DAgger 共用同一拍臂手、录制相机和 VR 输入。"""
    control_ns = time.monotonic_ns() if tick is None else int(tick["control_ns"])
    state = read_control_state(robot, tick)
    camera = channels.camera_timing(tick)
    seq = channels.vr.latest_sequence if tick is None else int(tick["vr_sequence"])
    vr = channels.vr.read_sequence(seq) if seq else None
    return Observation(state.arm, state.hand, control_ns, camera=camera, vr=vr)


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
