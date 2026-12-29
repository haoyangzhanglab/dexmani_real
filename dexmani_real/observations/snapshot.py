import time
from dataclasses import dataclass
import numpy as np
from dexmani_real.observations.alignment import AlignedObservation
from dexmani_real.robots.commands import RobotState
from dexmani_real.utils import fields, sample_is_fresh

# camera_floor 为本段物体跟踪允许引用的最早相机序号。
TICK_DTYPE = np.dtype([
    *fields("slot planned_ns control_ns cutoff_ns", "i8"),
    ("phase", "S20"),
    ("skip_reason", "S48"),
    ("generation", "i8"),
    *fields("arm_sequence hand_sequence camera_sequence vr_sequence cloud_sequence", "i8"),
    *fields("control_arm_sequence control_hand_sequence camera_floor reference_ns source_ns image_sequence", "i8"),
])

def capture_tick(streams, planned_ns=0, phase=""):
    tick = np.zeros((), TICK_DTYPE)
    tick["planned_ns"], tick["phase"] = planned_ns, phase

    # 逐路读取时仍可能发布新样本，读完序号后再确定截止时刻。
    tick["control_ns"] = time.monotonic_ns()
    for name, stream in streams.items():
        tick[name + "_sequence"] = stream.latest_sequence
    tick["cutoff_ns"] = time.monotonic_ns()
    return tick

@dataclass(frozen=True, slots=True)
class Observation(RobotState):
    control_timestamp_ns: int
    vr: dict | None = None
    aligned: AlignedObservation | None = None
    missing: str | None = None

    def alignment_issue(self) -> str | None:
        if self.missing:
            return self.missing
        # 点云计算期间原始观测可能已过期。
        assert self.aligned is not None
        return self.aligned.expiry_reason if time.monotonic_ns() >= self.aligned.expires_ns else None

def read_control_state(robot, tick) -> RobotState:
    """记录求解用的实测序号。冻结观测后设备仍可发布更新。"""
    state = robot.read_state()
    tick["control_arm_sequence"] = state.arm["sequence"]
    tick["control_hand_sequence"] = state.hand["sequence"] if state.hand is not None else 0
    return state

def read_vr_observation(streams, robot, *, tick) -> Observation:
    state = read_control_state(robot, tick)
    vr_seq = int(tick["vr_sequence"])
    vr = streams["vr"].read_sequence(vr_seq) if vr_seq else None
    return Observation(state.arm, state.hand, int(tick["control_ns"]), vr=vr)

def source_issue(name, packet, max_age_s, *, clock="timestamp_ns", now_ns=None) -> str | None:
    if packet is None:
        return f"{name}_unavailable"
    if now_ns is None:
        now_ns = time.monotonic_ns()
    return None if sample_is_fresh(packet[clock], max_age_s, now_ns) else f"{name}_stale"
