"""XHand SDK 状态、SDK / 255 触觉缓存与反馈时效。"""

from dataclasses import dataclass, field
from operator import index as integer_index
from typing import Any, NamedTuple

import numpy as np

from dexmani_real.kinematics import robot_model

# SDK error_manager.hpp 的汇总代码与 XHand 协议的原始板卡代码。
OVERCURRENT_WARNING_CODE = 1_501_035
COMMUNICATION_CRC_ERROR_CODE = 1_501_070
OVERCURRENT_BOARD_CODE = 110
CRC_BOARD_CODE = 307
TACTILE_BOARD_CODES = {
    1_501_018: 200,  # 合力不可用
    1_501_019: 201,  # 分布力不可用
    1_501_020: 202,  # 温度不可用
    1_501_021: 203,
    1_501_022: 205,
    1_501_023: 206,
    1_501_024: 207,
}
TACTILE_ERRORS = frozenset((*TACTILE_BOARD_CODES, *TACTILE_BOARD_CODES.values()))

# 指尖传感器接在各指末关节板上。
FINGER_COUNT = len(robot_model.XHAND_FINGERS)
TACTILE_CHANNELS = ("aggregate", "dense")
TACTILE_SCALE_DIVISOR = 255.0

WARNING_DTYPE = np.dtype(
    [
        ("timestamp_ns", "i8"),
        ("operation", "S32"),
        ("request_id", "i8"),
        ("sdk_code", "i4"),
        ("joint_mask", "?", robot_model.HAND_JOINT_SHAPE),
    ]
)

HAND_STATE_DTYPE = np.dtype(
    [
        ("qpos", "<f8", robot_model.HAND_JOINT_SHAPE),
        ("tactile_aggregate", "<f4", (FINGER_COUNT, 3)),
        ("tactile_dense", "<f4", (FINGER_COUNT, 120, 3)),
        # 每种触觉分别保留各指最后有效样本的查询起点，0 表示无有效样本。
        ("tactile_aggregate_timestamp_ns", "<u8", (FINGER_COUNT,)),
        ("tactile_dense_timestamp_ns", "<u8", (FINGER_COUNT,)),
        *((f"tactile_{name}_overcurrent", "?", (FINGER_COUNT,)) for name in TACTILE_CHANNELS),
        # 过流状态与关节位置共用来源时间，独立于逐指触觉缓存。
        ("overcurrent", "?"),
        ("overcurrent_joint_mask", "?", robot_model.HAND_JOINT_SHAPE),
        ("timestamp_ns", "<u8"),
    ]
)


@dataclass
class WarningSummary:
    """单轮常量空间统计。独立读告警只记为未归属，时间窗由 Raw 审核。"""

    count: int = 0
    first_ns: int | None = None
    last_ns: int | None = None
    affected_commands: int = 0
    unassigned: int = 0
    missed: int = 0

    def collect(self, stream, cursor: int, end: int) -> int:
        if end <= cursor:
            return cursor
        self.count += end - cursor
        # SharedMemoryRingBuffer 为正在写的下一槽留一格。长时间未轮询时仍保留可读的尾部。
        first = max(cursor + 1, stream.latest_sequence - stream.capacity + 2)
        self.missed += min(first - 1, end) - cursor
        if first > end:
            self.last_ns = None
            return end
        try:
            events = stream.read_range(first, end + 1)
        except BufferError:
            self.missed += end - first + 1
            self.last_ns = None
        else:
            if self.first_ns is None and not self.missed:
                self.first_ns = int(events["timestamp_ns"][0])
            self.last_ns = int(events["timestamp_ns"][-1])
            self.unassigned += int(np.count_nonzero(events["request_id"] == 0))
        return end


def tactile_calibration_flags(parameters: dict) -> dict[str, bool | None]:
    """复校结果与实际偏置独立记录。回执丢失时设备明确给出 bias_applied=None。"""
    calibration = parameters["tactile_calibration"]
    return {key: calibration[key] for key in ("calibrated", "bias_applied")}


def tactile_columns(channels) -> list[str]:
    """每个触觉载荷都与自己的采样时间一同读取。"""
    return [f"tactile_{channel}{suffix}" for channel in channels for suffix in ("", "_timestamp_ns", "_overcurrent")]


class TactileSample(NamedTuple):
    values: np.ndarray
    valid: np.ndarray


@dataclass
class XHandState:
    """每个请求的触觉通道都有一份 SDK 样本。valid 决定哪些手指可以更新缓存。"""

    qpos: np.ndarray
    timestamp_ns: int
    overcurrent: bool
    overcurrent_joint_mask: np.ndarray
    tactile: dict[str, TactileSample] = field(default_factory=dict)

    def update_feedback(self, frame: np.void) -> None:
        """写入本次实测，按指更新共享帧中的 SDK / 255 触觉值与来源时间。"""
        frame["qpos"] = self.qpos
        frame["overcurrent"] = self.overcurrent
        frame["overcurrent_joint_mask"] = self.overcurrent_joint_mask
        for channel, (values, valid) in self.tactile.items():
            key = f"tactile_{channel}"
            # 掩码沿合力的 XYZ 或分布力的 120×XYZ 广播，缺失指尖保留原值与原时间。
            mask = valid[:, None] if channel == "aggregate" else valid[:, None, None]
            np.divide(values, TACTILE_SCALE_DIVISOR, out=frame[key], where=mask)
            frame[f"{key}_timestamp_ns"][valid] = self.timestamp_ns
            frame[f"{key}_overcurrent"][valid] = self.overcurrent or self.overcurrent_joint_mask.any()
        frame["timestamp_ns"] = self.timestamp_ns


def clear_tactile(frame: np.void) -> None:
    for channel in TACTILE_CHANNELS:
        frame[f"tactile_{channel}"] = np.nan
        frame[f"tactile_{channel}_timestamp_ns"] = 0
        frame[f"tactile_{channel}_overcurrent"] = False


def parse_joints(state: Any, *, timed_out: bool = False) -> tuple[np.ndarray, dict[int, Any], np.ndarray] | None:
    # 串口超时可能给出零填充帧，独立的板卡故障仍须解析和上报。
    if timed_out and not any(j.commboard_err or j.jonitboard_err for j in state.finger_state):
        return None
    qpos = np.empty(robot_model.HAND_JOINT_SHAPE, dtype=np.float64)
    joints = {}
    crc_error = False
    overcurrent_joint_mask = np.zeros(robot_model.HAND_JOINT_SHAPE, dtype=bool)
    for joint in state.finger_state:
        index = integer_index(joint.id)
        if not 0 <= index < robot_model.HAND_DOF:
            raise ValueError(f"invalid XHand SDK joint id {index}")
        if index in joints:
            raise ValueError(f"duplicate XHand SDK joint id {index} ({robot_model.XHAND_SDK_JOINT_NAMES[index]})")
        joints[index] = joint
        qpos[index] = float(joint.position)
        comm_error = int(joint.commboard_err)
        # SDK 字段名实际拼写为 jonitboard_err。
        joint_error = int(joint.jonitboard_err)
        crc_error |= comm_error == CRC_BOARD_CODE
        if comm_error not in (0, CRC_BOARD_CODE) or joint_error not in (0, OVERCURRENT_BOARD_CODE):
            raise ValueError(
                f"joint/communication board fault at {robot_model.XHAND_SDK_JOINT_NAMES[index]} (SDK id {index}): "
                f"commboard_err={comm_error}, jointboard_err={joint_error}"
            )
        overcurrent_joint_mask[index] = joint_error == OVERCURRENT_BOARD_CODE
    if len(joints) != robot_model.HAND_DOF:
        missing = [name for i, name in enumerate(robot_model.XHAND_SDK_JOINT_NAMES) if i not in joints]
        raise ValueError(f"missing XHand SDK joints: {', '.join(missing)}")
    if crc_error:
        if overcurrent_joint_mask.any():
            raise ValueError("XHand board CRC and joint overcurrent in the same frame")
        return None
    return robot_model.validate_hand_qpos(qpos), joints, overcurrent_joint_mask


def _finger_force(sensor, dense: bool) -> np.ndarray:
    if dense:
        return np.asarray([(p.fx, p.fy, p.fz) for p in sensor.raw_force], dtype=np.float32)
    p = sensor.calc_force
    return np.asarray((p.fx, p.fy, p.fz), dtype=np.float32)


def tactile_samples(state, joints, summary_code, channels, bias):
    """按指尖板状态分别解析合力和分布力。不能定位的告警影响该模态的所有手指。"""
    summary_code = TACTILE_BOARD_CODES.get(summary_code, summary_code)
    tip_codes = []
    for finger_id in robot_model.XHAND_DISTAL_JOINT_IDS:
        try:
            code = int(joints[finger_id].tipboard_err)
        except (AttributeError, TypeError, ValueError, OverflowError):
            code = -1
        tip_codes.append(TACTILE_BOARD_CODES.get(code, code))

    sensors = state.sensor_data
    for name in TACTILE_CHANNELS:
        if name not in channels:
            continue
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
                    sample = _finger_force(sensors[index], dense)
                except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
                    continue
                if sample.shape == shape[1:]:
                    values[index] = sample
            if bias is not None:
                values -= bias[name]
        valid = np.isfinite(values).reshape(FINGER_COUNT, -1).all(axis=1)
        yield name, TactileSample(values, valid)


def tactile_validity(stamps, *, max_age_s, now_ns):
    """按指判断单帧或整段的采样时效。0 表示尚未采样。"""
    return (stamps > 0) & (stamps <= now_ns) & (stamps > now_ns - int(max_age_s * 1e9))
