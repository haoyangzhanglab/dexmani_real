"""XHand SDK 状态、SDK / 255 触觉缓存与反馈时效。"""

from dataclasses import dataclass, field
from operator import index as integer_index
from typing import Any, NamedTuple

import numpy as np

from dexmani_real.geometry import robot_model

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
TACTILE_AGGREGATE_SHAPE = (FINGER_COUNT, 3)
TACTILE_DENSE_SHAPE = (FINGER_COUNT, 120, 3)
TACTILE_SCALE_DIVISOR = 255.0

HAND_STATE_DTYPE = np.dtype(
    [
        ("qpos", "<f8", robot_model.HAND_JOINT_SHAPE),
        ("tactile_aggregate", "<f4", TACTILE_AGGREGATE_SHAPE),
        ("tactile_dense", "<f4", TACTILE_DENSE_SHAPE),
        # 每种触觉分别保留各指最后有效样本的查询起点，0 表示无有效样本。
        ("tactile_aggregate_timestamp_ns", "<u8", (FINGER_COUNT,)),
        ("tactile_dense_timestamp_ns", "<u8", (FINGER_COUNT,)),
        # 过流状态与关节位置共用来源时间，独立于逐指触觉缓存。
        ("overcurrent", "?"),
        ("overcurrent_joint_mask", "?", robot_model.HAND_JOINT_SHAPE),
        ("timestamp_ns", "<u8"),
    ]
)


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


def parse_joints(state: Any) -> tuple[np.ndarray, dict[int, Any], np.ndarray] | None:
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
    for i, name in enumerate(TACTILE_CHANNELS):
        if name not in channels:
            continue
        dense = name == "dense"
        usable = (0, OVERCURRENT_WARNING_CODE, 202, 200 if dense else 201)
        codes = tip_codes if summary_code in usable or summary_code in tip_codes else ()
        shape = TACTILE_DENSE_SHAPE if dense else TACTILE_AGGREGATE_SHAPE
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
                values -= bias[i]
        valid = np.isfinite(values).reshape(FINGER_COUNT, -1).all(axis=1)
        yield name, TactileSample(values, valid)


class XHandFeedback:
    """Owner 的逐指缓存。共享帧与录制、策略使用相同的 SDK / 255 单位。"""

    def __init__(self) -> None:
        self.frame = np.zeros(1, dtype=HAND_STATE_DTYPE)
        self.clear_tactile()

    def clear_tactile(self) -> None:
        for channel in TACTILE_CHANNELS:
            self.frame[f"tactile_{channel}"] = np.nan
            self.frame[f"tactile_{channel}_timestamp_ns"] = 0

    def consume(self, state: XHandState) -> None:
        frame = self.frame[0]
        frame["qpos"] = state.qpos
        frame["overcurrent"] = state.overcurrent
        frame["overcurrent_joint_mask"] = state.overcurrent_joint_mask
        for channel, (values, valid) in state.tactile.items():
            key = f"tactile_{channel}"
            # 掩码沿合力的 XYZ 或分布力的 120×XYZ 广播，缺失指尖保留原值与原时间。
            mask = valid[:, None] if channel == "aggregate" else valid[:, None, None]
            np.divide(values, TACTILE_SCALE_DIVISOR, out=frame[key], where=mask)
            frame[f"{key}_timestamp_ns"][valid] = state.timestamp_ns
        frame["timestamp_ns"] = state.timestamp_ns


def tactile_validity(frame, channel, *, max_age_s, now_ns):
    """返回当前时刻的五指有效性，完整模态要求五指均有效。"""
    if frame is None:
        return np.zeros(FINGER_COUNT, dtype=bool)
    stamps = frame[f"tactile_{channel}_timestamp_ns"][0]
    oldest_ns = max(0, now_ns - int(max_age_s * 1e9))
    return (stamps > oldest_ns) & (stamps <= now_ns)
