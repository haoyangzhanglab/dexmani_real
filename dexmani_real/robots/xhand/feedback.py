"""解析 XHand SDK 状态，按手指缓存触觉值及其来源时间。"""

from operator import attrgetter
from operator import index as integer_index
from typing import NamedTuple
import numpy as np
from dexmani_real.kinematics import robot_model
from dexmani_real.utils import require

OVERCURRENT_WARNING_CODE, COMMUNICATION_CRC_ERROR_CODE = 1_501_035, 1_501_070
OVERCURRENT_BOARD_CODE, CRC_BOARD_CODE = 110, 307
# 200 / 201 / 202 分别表示合力、分布力、温度不可用。板卡没有 204。
TACTILE_BOARD_CODES = dict(zip(range(1_501_018, 1_501_025), (200, 201, 202, 203, 205, 206, 207), strict=True))
TACTILE_ERRORS = frozenset((*TACTILE_BOARD_CODES, *TACTILE_BOARD_CODES.values()))

FINGER_COUNT = len(robot_model.XHAND_FINGER_DOFS)  # 指尖传感器接在各指末关节板上。
TACTILE_CHANNELS = ("aggregate", "dense")
TACTILE_SCALE_DIVISOR = 255.0

WARNING_DTYPE = np.dtype([
    ("timestamp_ns", "i8"),
    ("operation", "S32"),
    ("request_id", "i8"),
    ("sdk_code", "i4"),
    ("joint_mask", "?", robot_model.HAND_JOINT_SHAPE),
])

HAND_STATE_DTYPE = np.dtype([
    ("qpos", "f8", robot_model.HAND_JOINT_SHAPE),
    # 触觉缓存按指计时，0 表示尚无有效值。
    ("tactile_aggregate", "f4", (FINGER_COUNT, 3)),
    ("tactile_dense", "f4", (FINGER_COUNT, 120, 3)),
    *((f"tactile_{name}_timestamp_ns", "u8", FINGER_COUNT) for name in TACTILE_CHANNELS),
    # 过流状态与关节共用来源时间。
    ("overcurrent", "?"),
    ("overcurrent_joint_mask", "?", robot_model.HAND_JOINT_SHAPE),
    ("timestamp_ns", "u8")
])

def tactile_calibration_flags(parameters: dict) -> dict[str, bool | None]:
    """复校结果与偏置是否生效独立记录。回执丢失时父进程用 None 表示偏置状态未知。"""
    return {key: parameters["tactile_calibration"][key] for key in ("calibrated", "bias_applied")}

def tactile_columns(channels) -> list[str]:
    return [f"tactile_{channel}{suffix}" for channel in channels for suffix in ("", "_timestamp_ns")]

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

    def update_feedback(self, frame: np.void) -> None:
        frame["qpos"], frame["timestamp_ns"] = self.qpos, self.timestamp_ns
        frame["overcurrent"], frame["overcurrent_joint_mask"] = self.overcurrent, self.overcurrent_joint_mask
        for channel, (values, valid) in self.tactile.items():
            key = f"tactile_{channel}"
            # 将手指轴移到末尾，两种触觉都能直接广播同一维度的有效掩码。
            np.divide(values.T, TACTILE_SCALE_DIVISOR, out=frame[key].T, where=valid)
            frame[f"{key}_timestamp_ns"][valid] = self.timestamp_ns

def clear_tactile(frame: np.void) -> None:
    for channel in TACTILE_CHANNELS:
        frame[f"tactile_{channel}"] = np.nan
        frame[f"tactile_{channel}_timestamp_ns"] = 0

def parse_joint_boards(state, *, timed_out: bool):
    # 超时的零填充帧没有有效关节 ID，独立的板卡故障仍须上报。
    raw = state.finger_state
    if timed_out and not any(j.commboard_err or j.jonitboard_err for j in raw):
        return None
    joints = sorted(raw, key=lambda joint: integer_index(joint.id))
    require([j.id for j in joints] == list(range(robot_model.HAND_DOF)), "missing or duplicate XHand joint id")

    crc_error = False
    overcurrent_mask = np.empty(robot_model.HAND_DOF, dtype=bool)
    for i, joint in enumerate(joints):
        comm_code, joint_code = int(joint.commboard_err), int(joint.jonitboard_err)  # SDK 字段拼作 jonitboard_err。
        if comm_code not in (0, CRC_BOARD_CODE) or joint_code not in (0, OVERCURRENT_BOARD_CODE):
            raise ValueError(f"XHand SDK id {i}: commboard_err={comm_code}, jointboard_err={joint_code}")
        crc_error |= comm_code == CRC_BOARD_CODE
        overcurrent_mask[i] = joint_code == OVERCURRENT_BOARD_CODE

    if crc_error:
        require(not overcurrent_mask.any(), "XHand board CRC and joint overcurrent in the same frame")
        return None
    return joints, overcurrent_mask

def tactile_samples(state, joints, summary_code, channels, bias):
    """按指尖板状态分别解析合力和分布力。不能定位的告警影响该模态的所有手指。"""
    summary_code, tip_codes = TACTILE_BOARD_CODES.get(summary_code, summary_code), []
    for joint_id in robot_model.XHAND_DISTAL_JOINT_IDS:
        try:
            code = int(joints[joint_id].tipboard_err)
        except (AttributeError, TypeError, ValueError, OverflowError):
            code = -1
        tip_codes.append(TACTILE_BOARD_CODES.get(code, code))

    sensors, force = state.sensor_data, attrgetter("fx", "fy", "fz")
    for channel in channels:
        dense = channel == "dense"
        # 温度或另一种力信号失效时，本通道仍可用。
        usable_codes = (0, OVERCURRENT_WARNING_CODE, 202, 200 if dense else 201)
        finger_codes = tip_codes if summary_code in usable_codes or summary_code in tip_codes else ()

        shape = HAND_STATE_DTYPE[f"tactile_{channel}"].shape
        values = np.full(shape, np.nan, dtype=np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            for finger, code in enumerate(finger_codes):
                if code not in usable_codes:
                    continue
                try:
                    sensor = sensors[finger]
                    xyz = list(map(force, sensor.raw_force)) if dense else force(sensor.calc_force)
                    sample = np.asarray(xyz, dtype=np.float32)
                except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
                    continue
                if sample.shape == shape[1:]:
                    values[finger] = sample

            if bias is not None:
                values -= bias[channel]

        # 每个通道按指计时，任一分量无效时该指沿用此通道的旧缓存。
        yield channel, TactileSample(values, np.isfinite(values).reshape(FINGER_COUNT, -1).all(axis=1))
