"""XHand SDK 状态、SDK / 255 触觉缓存与反馈时效。"""

from operator import attrgetter
from operator import index as integer_index
from typing import NamedTuple
import numpy as np
from dexmani_real.kinematics import robot_model
from dexmani_real.utils import require

OVERCURRENT_WARNING_CODE, COMMUNICATION_CRC_ERROR_CODE = 1_501_035, 1_501_070  # SDK 汇总代码与 XHand 原始板卡码。
OVERCURRENT_BOARD_CODE, CRC_BOARD_CODE = 110, 307
# 200 / 201 / 202 分别表示合力、分布力、温度不可用。板卡没有 204。
TACTILE_BOARD_CODES = dict(zip(range(1_501_018, 1_501_025), (200, 201, 202, 203, 205, 206, 207), strict=True))
TACTILE_ERRORS = frozenset((*TACTILE_BOARD_CODES, *TACTILE_BOARD_CODES.values()))

FINGER_COUNT = len(robot_model.XHAND_FINGERS)  # 指尖传感器接在各指末关节板上。
TACTILE_CHANNELS = ("aggregate", "dense")
TACTILE_SCALE_DIVISOR = 255.0

WARNING_DTYPE = np.dtype([("timestamp_ns", "i8"), ("operation", "S32"), ("request_id", "i8"), ("sdk_code", "i4"),
                          ("joint_mask", "?", robot_model.HAND_JOINT_SHAPE)])

HAND_STATE_DTYPE = np.dtype([
    ("qpos", "f8", robot_model.HAND_JOINT_SHAPE),
    # 触觉缓存按指计时，0 表示尚无有效值。
    ("tactile_aggregate", "f4", (FINGER_COUNT, 3)),
    ("tactile_dense", "f4", (FINGER_COUNT, 120, 3)),
    *((f"tactile_{name}_timestamp_ns", "u8", FINGER_COUNT) for name in TACTILE_CHANNELS),
    *((f"tactile_{name}_overcurrent", "?", FINGER_COUNT) for name in TACTILE_CHANNELS),
    # 过流状态与关节共用来源时间。
    ("overcurrent", "?"),
    ("overcurrent_joint_mask", "?", robot_model.HAND_JOINT_SHAPE),
    ("timestamp_ns", "u8")
])

def tactile_calibration_flags(parameters: dict) -> dict[str, bool | None]:
    """复校结果与实际偏置独立记录。回执丢失时设备明确给出 bias_applied=None。"""
    return {key: parameters["tactile_calibration"][key] for key in ("calibrated", "bias_applied")}

def tactile_columns(channels) -> list[str]:
    return [f"tactile_{channel}{suffix}" for channel in channels for suffix in ("", "_timestamp_ns", "_overcurrent")]

class TactileSample(NamedTuple):
    values: np.ndarray
    valid: np.ndarray

class XHandState(NamedTuple):
    """每个请求的触觉通道都有一份 SDK 样本。valid 决定哪些手指可以更新缓存。"""
    qpos: np.ndarray
    timestamp_ns: int
    overcurrent: bool
    overcurrent_joint_mask: np.ndarray
    tactile: dict[str, TactileSample]

    def update_feedback(self, frame: np.void) -> None:  # 写入本次实测，按指更新共享帧中的 SDK / 255 触觉值与来源时间。
        frame["qpos"], frame["timestamp_ns"] = self.qpos, self.timestamp_ns
        frame["overcurrent"], frame["overcurrent_joint_mask"] = self.overcurrent, self.overcurrent_joint_mask
        for channel, (values, valid) in self.tactile.items():
            key = f"tactile_{channel}"
            # 将手指轴移到末尾，两种触觉都能直接广播同一维度的有效掩码。
            np.divide(values.T, TACTILE_SCALE_DIVISOR, out=frame[key].T, where=valid)
            frame[f"{key}_timestamp_ns"][valid] = self.timestamp_ns
            frame[f"{key}_overcurrent"][valid] = self.overcurrent

def clear_tactile(frame: np.void) -> None:
    for key in tactile_columns(TACTILE_CHANNELS):
        frame[key] = np.nan if frame[key].dtype.kind == "f" else 0

def parse_joints(state, *, timed_out: bool):
    raw = state.finger_state  # 超时的零填充帧没有有效关节 ID。独立的板卡故障仍须上报。
    if timed_out and not any(j.commboard_err or j.jonitboard_err for j in raw):
        return None
    joints = sorted(raw, key=lambda joint: integer_index(joint.id))
    require([j.id for j in joints] == list(range(robot_model.HAND_DOF)), "missing or duplicate XHand joint id")
    crc_error = False
    overcurrent = np.empty(robot_model.HAND_DOF, dtype=bool)
    for i, joint in enumerate(joints):
        comm, board = int(joint.commboard_err), int(joint.jonitboard_err)  # SDK 字段拼作 jonitboard_err。
        if comm not in (0, CRC_BOARD_CODE) or board not in (0, OVERCURRENT_BOARD_CODE):
            raise ValueError(f"XHand SDK id {i}: commboard_err={comm}, jointboard_err={board}")
        crc_error |= comm == CRC_BOARD_CODE
        overcurrent[i] = board == OVERCURRENT_BOARD_CODE
    if crc_error:
        require(not overcurrent.any(), "XHand board CRC and joint overcurrent in the same frame")
        return None
    qpos = np.array([j.position for j in joints], dtype=np.float64)
    return robot_model.validate_hand_qpos(qpos), joints, overcurrent

def tactile_samples(state, joints, summary_code, channels, bias):
    """按指尖板状态分别解析合力和分布力。不能定位的告警影响该模态的所有手指。"""
    summary_code, tip_codes = TACTILE_BOARD_CODES.get(summary_code, summary_code), []
    for finger_id in robot_model.XHAND_DISTAL_JOINT_IDS:
        try:
            code = int(joints[finger_id].tipboard_err)
        except (AttributeError, TypeError, ValueError, OverflowError):
            code = -1
        tip_codes.append(TACTILE_BOARD_CODES.get(code, code))
    sensors, force = state.sensor_data, attrgetter("fx", "fy", "fz")
    for name in channels:
        dense = name == "dense"
        usable = (0, OVERCURRENT_WARNING_CODE, 202, 200 if dense else 201)
        codes = tip_codes if summary_code in usable or summary_code in tip_codes else ()
        shape = HAND_STATE_DTYPE[f"tactile_{name}"].shape
        values = np.full(shape, np.nan, dtype=np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            for index, code in enumerate(codes):
                if code not in usable:
                    continue
                try:
                    sensor = sensors[index]
                    xyz = list(map(force, sensor.raw_force)) if dense else force(sensor.calc_force)
                    sample = np.asarray(xyz, dtype=np.float32)
                except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
                    continue
                if sample.shape == shape[1:]:
                    values[index] = sample
            if bias is not None:
                values -= bias[name]
        yield name, TactileSample(values, np.isfinite(values).reshape(FINGER_COUNT, -1).all(axis=1))
