import time
from dataclasses import dataclass
import numpy as np
from dexmani_real.configs.real import HOI_POINT_SHAPE
from dexmani_real.observations.alignment import HISTORY_SAMPLES, AlignedObservation
from dexmani_real.robots.commands import RobotState
from dexmani_real.utils import fields, reject_if, sample_is_fresh
from dexmani_real.utils.shared_memory import SPAWN, SharedMemoryRingBuffer

# 组合观测的 recv_ts_ns 取腕部与关键点中较早的接收时刻。
VR_DTYPE = np.dtype([("wrist_pos", "f8", 3), ("wrist_quat_wxyz", "f8", 4),
                     ("landmarks", "f8", (21, 3))] + fields("recv_ts_ns wrist_recv_ts_ns landmarks_recv_ts_ns", "u8") +
                    fields("wrist_sequence_id landmarks_sequence_id", "u8"), align=True)
CLOUD_DTYPE = np.dtype([("request_sequence", "u8"), ("object_pointcloud", "f4", HOI_POINT_SHAPE)] +
                       fields("sequence_id timestamp_ns", "i8"))

CAMERA_TIMESTAMPS = ("timestamp_ns", "rgb_timestamp_ns", "depth_timestamp_ns")
RGBD_FRAME_FIELDS = np.dtype([(key, "<u8") for key in CAMERA_TIMESTAMPS] + fields("color_frame_number depth_frame_number", "<i8"))

class SensorChannels:
    def __init__(self, *, camera, vr: bool, hoi: bool, depth_enabled: bool):
        reject_if(hoi and (camera is None or not depth_enabled), "HOI requires RGB-D")
        self.camera = None
        if camera is not None:
            clocks = CAMERA_TIMESTAMPS if depth_enabled else CAMERA_TIMESTAMPS[:2]
            shape = camera.image_shape
            fields: list[tuple] = [(k, RGBD_FRAME_FIELDS[k]) for k in (*clocks, "color_frame_number")]
            fields.append(("rgb", "u1", (*shape, 3)))
            if depth_enabled:
                fields.extend([("depth_frame_number", "<i8"), ("depth", "<u2", shape)])
            self.camera = SharedMemoryRingBuffer(np.dtype(fields), max(HISTORY_SAMPLES + 2, 2 * camera.fps + 4))
        self.vr = SharedMemoryRingBuffer(VR_DTYPE, capacity=320) if vr else None
        self.is_running = SPAWN.RawValue("b", True)

        request = [("active", "?"), ("after_ns", "u8"), ("after_sequence", "u8")]  # 保留原帧的序号和时钟，另记点云发布序号。
        self.hoi_request = SharedMemoryRingBuffer(request) if hoi else None
        self.hoi_ready = SPAWN.RawValue("b", False) if hoi else None
        self.cloud = SharedMemoryRingBuffer(CLOUD_DTYPE) if hoi else None

    def request_hoi(self, *, active: bool) -> None:
        assert self.hoi_request is not None and self.camera is not None
        self.hoi_request.write(active=active, after_ns=time.monotonic_ns(), after_sequence=self.camera.latest_sequence)

    def read_cloud(self, sequence=None, *, payload=False):
        assert self.cloud is not None and self.hoi_request is not None
        if sequence is None:
            sequence = self.cloud.latest_sequence
        if not sequence:
            return None
        fields = None if payload else ("request_sequence", "timestamp_ns", "sequence_id")
        data = self.cloud.read_sequence(sequence, fields=fields)
        return data if data["request_sequence"] == self.hoi_request.latest_sequence else None

def sample_streams(robot, channels):
    streams = {"arm": robot.arm.io.feedback}
    if robot.hand:
        streams["hand"] = robot.hand.io.feedback
    if channels:
        streams.update({k: v for k in ("camera", "vr", "cloud") if (v := getattr(channels, k)) is not None})
    return streams

STREAMS = ("arm", "hand", "camera", "vr", "cloud")
# camera_floor 为本段物体跟踪允许引用的最早相机序号。
TICK_DTYPE = np.dtype(
    fields("slot planned_ns control_ns cutoff_ns", "i8") + [("phase", "S20"), ("skip_reason", "S48"), ("generation", "i8")] +
    [(name + "_sequence", "i8") for name in STREAMS] +
    fields("control_arm_sequence control_hand_sequence camera_floor reference_ns source_ns image_sequence", "i8"))

def capture_tick(streams, planned_ns=0, phase=""):
    tick = np.zeros((), TICK_DTYPE)
    tick["planned_ns"], tick["phase"] = planned_ns, phase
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

    def alignment_issue(self) -> str | None:  # 点云或对齐失败优先。计算成功后仍按原始观测的截止时间复核。
        if self.missing:
            return self.missing
        assert self.aligned is not None
        return self.aligned.expiry_reason if time.monotonic_ns() >= self.aligned.expires_ns else None

def read_control_state(robot, tick) -> RobotState:
    """记录求解用的实测序号。冻结观测后设备仍可发布更新。"""
    state = robot.read_state()
    tick["control_arm_sequence"] = state.arm["sequence"]
    if state.hand is not None:
        tick["control_hand_sequence"] = state.hand["sequence"]
    return state

def read_vr_observation(channels, robot, *, tick) -> Observation:
    state = read_control_state(robot, tick)
    seq = int(tick["vr_sequence"])
    vr = channels.vr.read_sequence(seq) if seq else None
    return Observation(state.arm, state.hand, int(tick["control_ns"]), vr=vr)

def source_issue(name, packet, max_age_s, *, clock="timestamp_ns") -> str | None:
    if packet is None:
        return f"{name}_unavailable"
    if not sample_is_fresh(packet[clock], max_age_s, time.monotonic_ns()):
        return f"{name}_stale"
    return None
