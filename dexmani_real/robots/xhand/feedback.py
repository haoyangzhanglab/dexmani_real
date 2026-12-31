"""解析 XHand SDK 状态，按手指缓存触觉值及其来源时间。"""

from operator import attrgetter
import numpy as np
from dexmani_real.kinematics import robot_model
from dexmani_real.utils import require

OVERCURRENT_WARNING_CODE, COMMUNICATION_CRC_ERROR_CODE = 1_501_035, 1_501_070
OVERCURRENT_BOARD_CODE, CRC_BOARD_CODE = 110, 307
# 200 / 201 / 202 分别表示合力、分布力、温度不可用。板卡没有 204。
CALIBRATION_FAILED = 203
TACTILE_BOARD_CODES = dict(zip(
    range(1_501_018, 1_501_025),
    (200, 201, 202, CALIBRATION_FAILED, 205, 206, 207),
    strict=True,
))

FINGER_COUNT = len(robot_model.XHAND_FINGER_DOFS)  # 指尖传感器接在各指末关节板上。
TACTILE_CHANNELS = ("aggregate", "dense")
TACTILE_TIMESTAMPS = tuple(f"tactile_{name}_timestamp_ns" for name in TACTILE_CHANNELS)
_force_xyz = attrgetter("fx", "fy", "fz")

WARNING_DTYPE = np.dtype([
    ("timestamp_ns", "i8"),
    ("operation", "S32"),
    ("request_id", "i8"),
    ("sdk_code", "i4"),
    ("joint_mask", "?", robot_model.HAND_JOINT_SHAPE),
])

HAND_STATE_DTYPE = np.dtype([
    ("qpos", "f8", robot_model.HAND_JOINT_SHAPE),
    ("current_ma", "i2", robot_model.HAND_JOINT_SHAPE),
    *(
        (key, "u2", robot_model.HAND_JOINT_SHAPE)
        for key in ("temperature_raw", "commboard_err", "jointboard_err", "tipboard_err")
    ),
    # fx、fy 有符号而 fz 无符号，统一用 int16 保留原始计数。
    ("tactile_aggregate", "i2", (FINGER_COUNT, 3)),
    ("tactile_dense", "i2", (FINGER_COUNT, 120, 3)),
    # 各指可独立复用旧样本，时间 0 表示尚无读数。
    *((key, "u8", FINGER_COUNT) for key in TACTILE_TIMESTAMPS),
    # 过流状态与关节共用来源时间。
    ("overcurrent", "?"),
    ("overcurrent_joint_mask", "?", robot_model.HAND_JOINT_SHAPE),
    ("timestamp_ns", "u8"),
    ("reply_ns", "u8"),
])

def hand_state_dtype(channels) -> np.dtype:
    inactive = set(TACTILE_CHANNELS).difference(channels)
    if not inactive:
        return HAND_STATE_DTYPE
    unused = {f"tactile_{name}{suffix}" for name in inactive for suffix in ("", "_timestamp_ns")}
    return np.dtype([field for field in HAND_STATE_DTYPE.descr if field[0] not in unused])

def valid_tactile_counts(counts: np.ndarray) -> np.ndarray:
    """逐个三轴向量核对 SDK 的 int8、int8、uint8 取值范围。"""
    x, y, z = np.moveaxis(counts, -1, 0)
    return (x >= -128) & (x <= 127) & (y >= -128) & (y <= 127) & (z >= 0) & (z <= 255)

def parse_joint_boards(state, *, timed_out: bool):
    # 超时的零填充帧没有有效关节 ID，独立的板卡故障仍须上报。
    raw = state.finger_state
    if timed_out and not any(joint.commboard_err or joint.jonitboard_err for joint in raw):
        return None

    require(len(raw) == robot_model.HAND_DOF, "wrong XHand joint count")
    joints = [None] * robot_model.HAND_DOF
    crc_error = False
    overcurrent_mask = np.empty(robot_model.HAND_DOF, dtype=bool)
    for joint in raw:
        joint_id = joint.id
        if not 0 <= joint_id < len(joints) or joints[joint_id] is not None:
            raise ValueError(f"invalid or duplicate XHand joint id {joint_id}")
        joints[joint_id] = joint

        comm_code = joint.commboard_err
        joint_code = joint.jonitboard_err
        if comm_code not in (0, CRC_BOARD_CODE) or joint_code not in (0, OVERCURRENT_BOARD_CODE):
            raise ValueError(
                f"XHand SDK id {joint_id}: commboard_err={comm_code}, jointboard_err={joint_code}"
            )
        crc_error |= comm_code == CRC_BOARD_CODE
        overcurrent_mask[joint_id] = joint_code == OVERCURRENT_BOARD_CODE

    if crc_error:
        require(not overcurrent_mask.any(), "XHand board CRC and joint overcurrent in the same frame")
        return None
    return joints, overcurrent_mask

def update_tactile(frame, sensors, summary_code, channels):
    """按指尖板状态分别解析合力和分布力。不能定位的告警影响该模态的所有手指。"""
    tip_codes = frame["tipboard_err"].take(robot_model.XHAND_DISTAL_JOINT_IDS).tolist()
    for channel in channels:
        dense = channel == "dense"
        # 温度或另一种力信号失效时，本通道仍可用。
        usable_codes = (0, OVERCURRENT_WARNING_CODE, 202, 200 if dense else 201)
        if summary_code not in usable_codes and summary_code not in tip_codes:
            continue

        key = f"tactile_{channel}"
        forces, stamps = frame[key], frame[f"{key}_timestamp_ns"]
        for finger, code in enumerate(tip_codes):
            if code in usable_codes:
                sensor = sensors[finger]
                forces[finger] = (
                    list(map(_force_xyz, sensor.raw_force)) if dense else _force_xyz(sensor.calc_force)
                )
                stamps[finger] = frame["timestamp_ns"]
