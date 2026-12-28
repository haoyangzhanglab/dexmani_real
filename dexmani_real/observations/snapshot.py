import time
from dataclasses import dataclass
import numpy as np
from dexmani_real.configs.real import HOI_POINT_SHAPE
from dexmani_real.observations.alignment import HISTORY_SAMPLES, AlignedObservation
from dexmani_real.robots.commands import RobotState
from dexmani_real.utils import fields, reject_if, sample_is_fresh
from dexmani_real.utils.shared_memory import SPAWN, SharedMemoryRingBuffer

# 组合观测的 recv_ts_ns 取腕部与关键点中较早的接收时刻。
VR_DTYPE = np.dtype(
    [
        ("wrist_pos", "f8", 3),
        ("wrist_quat_wxyz", "f8", 4),
        ("landmarks", "f8", (21, 3)),
        *fields("recv_ts_ns wrist_recv_ts_ns landmarks_recv_ts_ns wrist_sequence_id landmarks_sequence_id", "u8"),
    ],
    align=True,
)

# 点云单独发布，仍按原相机帧的序号和时间对齐。
CLOUD_DTYPE = np.dtype([
    ("request_sequence", "u8"),
    ("object_pointcloud", "f4", HOI_POINT_SHAPE),
    *fields("sequence_id timestamp_ns", "i8"),
])

CAMERA_TIMESTAMPS = ("timestamp_ns", "rgb_timestamp_ns", "depth_timestamp_ns")
RGBD_FRAME_FIELDS = np.dtype(
    [(key, "<u8") for key in CAMERA_TIMESTAMPS]
    + fields("color_frame_number depth_frame_number", "<i8")
)

class SensorChannels:
    def __init__(self, *, camera, vr: bool, hoi: bool, depth_enabled: bool):
        reject_if(hoi and (camera is None or not depth_enabled), "HOI requires RGB-D")
        self.camera = None
        if camera is not None:
            clocks = CAMERA_TIMESTAMPS if depth_enabled else CAMERA_TIMESTAMPS[:2]
            shape = camera.image_shape
            frame_fields: list[tuple] = [(k, RGBD_FRAME_FIELDS[k]) for k in (*clocks, "color_frame_number")]
            frame_fields.append(("rgb", "u1", (*shape, 3)))
            if depth_enabled:
                frame_fields.extend([("depth_frame_number", "<i8"), ("depth", "<u2", shape)])
            self.camera = SharedMemoryRingBuffer(np.dtype(frame_fields), max(HISTORY_SAMPLES + 2, 2 * camera.fps + 4))

        self.vr = SharedMemoryRingBuffer(VR_DTYPE, capacity=320) if vr else None
        self.is_running = SPAWN.RawValue("b", True)

        self.hoi_request = self.cloud = None
        if hoi:
            request = [("active", "?"), ("after_ns", "u8"), ("after_sequence", "u8")]
            self.hoi_request = SharedMemoryRingBuffer(request)
            self.hoi_ready = SPAWN.RawValue("b", False)
            self.cloud = SharedMemoryRingBuffer(CLOUD_DTYPE)

    def request_hoi(self, *, active: bool) -> None:
        assert self.hoi_request is not None and self.camera is not None
        self.hoi_request.write(active=active, after_ns=time.monotonic_ns(), after_sequence=self.camera.latest_sequence)

    def read_cloud(self, sequence=None, *, payload=False):
        assert self.cloud is not None and self.hoi_request is not None
        sequence = self.cloud.latest_sequence if sequence is None else sequence
        if not sequence:
            return None
        columns = None if payload else ("request_sequence", "timestamp_ns", "sequence_id")
        cloud = self.cloud.read_sequence(sequence, fields=columns)
        return cloud if cloud["request_sequence"] == self.hoi_request.latest_sequence else None

def sample_streams(robot, channels):
    streams = {name: device.io.feedback for name in ("arm", "hand") if (device := getattr(robot, name))}
    if channels:
        streams.update({
            name: stream
            for name in ("camera", "vr", "cloud")
            if (stream := getattr(channels, name)) is not None
        })
    return streams

STREAMS = ("arm", "hand", "camera", "vr", "cloud")
# camera_floor 为本段物体跟踪允许引用的最早相机序号。
TICK_DTYPE = np.dtype([
    *fields("slot planned_ns control_ns cutoff_ns", "i8"),
    ("phase", "S20"),
    ("skip_reason", "S48"),
    ("generation", "i8"),
    *((name + "_sequence", "i8") for name in STREAMS),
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
    state, vr_seq = read_control_state(robot, tick), int(tick["vr_sequence"])
    vr = streams["vr"].read_sequence(vr_seq) if vr_seq else None
    return Observation(state.arm, state.hand, int(tick["control_ns"]), vr=vr)

def source_issue(name, packet, max_age_s, *, clock="timestamp_ns", now_ns=None) -> str | None:
    if packet is None:
        return f"{name}_unavailable"
    if now_ns is None:
        now_ns = time.monotonic_ns()
    return None if sample_is_fresh(packet[clock], max_age_s, now_ns) else f"{name}_stale"
