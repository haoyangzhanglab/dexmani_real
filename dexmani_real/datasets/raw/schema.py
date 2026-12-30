import json
from contextlib import contextmanager
from functools import partial
import numpy as np
from dexmani_real.actions import ACTION_SPECS
from dexmani_real.kinematics import robot_model
from dexmani_real.observations.streams import CLOUD_DTYPE, RGBD_FRAME_FIELDS, VR_DTYPE
from dexmani_real.robots.xarm7.protocol import ARM_RECEIPT_FIELDS, ARM_STATE_DTYPE
from dexmani_real.robots.xhand.feedback import WARNING_DTYPE, hand_state_dtype, valid_tactile_counts
from dexmani_real.utils import fields, require
from dexmani_real.utils.shared_memory import sample_dtype

class RawDataError(ValueError):
    """一轮数据自身的错误。写盘、程序和系统故障单独上抛。"""

    def __init__(self, reason, *, tick=None, device=None, timestamp_ns=None):
        super().__init__(reason)
        self.tick, self.device, self.timestamp_ns = tick, device, timestamp_ns

require_raw = partial(require, error=RawDataError)

def positive_increasing(values):
    return not values.size or (values[0] > 0 and (values[1:] > values[:-1]).all())

def reject_first(mask, reason, device, *, stamps=None, ticks=None):
    if mask.any():
        row = int(mask.argmax())
        stamp_ns = None if stamps is None else int(stamps[row])
        tick = row if ticks is None else int(ticks[row])
        raise RawDataError(reason, tick=tick, device=device, timestamp_ns=stamp_ns)

@contextmanager
def raw_input():
    # 仅在读取、解析 Raw 时使用，避免把计算或写入故障归为坏数据。
    try:
        yield
    except RawDataError:
        raise
    except OSError as exc:
        # h5py 文件损坏通常没有系统 errno。权限、磁盘和设备 I/O 错误要中止导出。
        if exc.errno is not None and not isinstance(exc, FileNotFoundError):
            raise
        raise RawDataError(str(exc)) from exc
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        raise RawDataError(str(exc)) from exc

STAGING_PREFIX = ".tmp_"
CONTROL_SOURCES = {
    "teleop": {b"EXPERT": b"teleop"},
    "policy_rollout": {b"POLICY": b"policy"},
    "dagger_intervention": {b"EXPERT": b"expert", b"POLICY": b"policy"},
}

TACTILE_FINGER_ORDER = "thumb,index,middle,ring,pinky"
NORMAL_ENDINGS = ("operator", "quit", "duration_complete")

EVENT_DTYPE = np.dtype([("timestamp_ns", "i8"), ("tick", "i8"), ("name", "S48")])
COMMAND_DTYPE = np.dtype([
    *fields("command_id tick", "i8"),
    *fields("source kind", "S10"),
    *fields("request_slot action_index", "i8"),
    ("hand_mapping", "S8"),
    ("stage", "S32"),

    *fields("attempt_ns submit_by_ns arm_expires_ns arm_published_ns", "i8"),
    *ARM_RECEIPT_FIELDS,
    *fields("arm_feedback_ns arm_feedback_sequence", "i8"),
    ("arm_target", "f8", robot_model.ARM_DOF),
    ("hand_target", "f8", robot_model.HAND_DOF),

    *fields("hand_request_id hand_feedback_ns hand_confirmed_ns", "i8"),
    *fields("sdk_started_ns sdk_reply_ns", "i8"),
    ("sdk_code", "i4"),

    ("request", "f8", max(spec.dim for spec in ACTION_SPECS.values())),
    ("request_size", "i1"),
    ("overcurrent", "?"),
])

def interruption_reason(source: dict) -> str | None:
    reason, detail = source["termination_reason"], source["termination_details"]
    if reason not in NORMAL_ENDINGS:
        return f"{reason} ({detail})" if detail and detail != reason else str(reason or "unknown termination")
    if source["failure_tick"] is not None:
        return f"submission_failure at tick {source['failure_tick']}"
    if source["error_stages"]:
        return f"episode_error {source['error_stages']}"
    return None

def validate_task_label(task_label) -> None:
    require(isinstance(task_label, str) and task_label.strip() and "\0" not in task_label, "invalid task_label")

def numeric_metadata_scalar(meta, key):
    value = np.asarray(meta[key])
    require_raw(not value.ndim and value.dtype.kind in "fiu", f"Raw metadata {key}: expected numeric scalar")
    return float(value)

def stream_dtypes(tactile_channels) -> dict[str, np.dtype]:
    # 相机像素另存为视频和深度数组，帧表只保留时钟和帧号。
    return {
        "arm": sample_dtype(ARM_STATE_DTYPE),
        "hand": sample_dtype(hand_state_dtype(tactile_channels)),
        "overcurrent": sample_dtype(WARNING_DTYPE),
        "camera": sample_dtype(RGBD_FRAME_FIELDS),
        "vr": sample_dtype(VR_DTYPE),
        "cloud": sample_dtype(CLOUD_DTYPE),
    }

def validate_timing(name: str, rows: np.ndarray, ticks: np.ndarray) -> None:
    """来源时间可重复。录制可从任意正序号开始，后续样本必须连续。"""
    if not len(rows):
        require_raw(name == "overcurrent", f"empty {name} stream")
        return

    sequence = rows["sequence"]
    available_ns = rows["available_ns"]
    # Raw 时钟都是 64 位，超出有符号范围的源时间按负值拒绝。
    source_ns = rows["recv_ts_ns" if name == "vr" else "timestamp_ns"].view(available_ns.dtype)

    require_raw(sequence[0] > 0 and (np.diff(sequence) == 1).all(), f"invalid {name} sequence")
    for values in (source_ns, available_ns):
        require_raw(values[0] > 0 and (values[1:] >= values[:-1]).all(), f"invalid {name} timestamps")
    require_raw((source_ns <= available_ns).all(), f"{name}: published before sample")

    if name == "hand":
        reply_ns = rows["reply_ns"]
        require_raw(
            ((rows["timestamp_ns"] <= reply_ns) & (reply_ns <= rows["available_ns"])).all(),
            "invalid hand reply time",
        )

    if name == "overcurrent":
        # 独立采样的异步告警没有对应请求，编号为 0。
        require_raw((rows["request_id"] >= 0).all(), "invalid overcurrent event")
        return

    latest_seq = ticks[name + "_sequence"]
    invalid = (latest_seq < sequence[0]) | (latest_seq > sequence[-1])
    invalid[1:] |= latest_seq[1:] < latest_seq[:-1]
    reject_first(invalid, f"invalid {name} tick index", name)

    visible_ns = available_ns[latest_seq - sequence[0]]
    reject_first(
        visible_ns > ticks["cutoff_ns"], f"{name} samples outside recorded tick cutoff", name,
        stamps=visible_ns,
    )

def validate_joint_feedback(name: str, rows: np.ndarray, ticks: np.ndarray, metadata) -> None:
    names = json.loads(metadata[f"{name}_joint_names"])
    require_raw(
        metadata["joint_units"] == "rad" and names == list(robot_model.JOINT_NAMES[name]),
        f"invalid {name} joint metadata",
    )

    # 求解可使用冻结后的实测。未进入求解的等待拍允许序号为 0。
    control_seq = ticks[f"control_{name}_sequence"]
    outside = (control_seq < ticks[f"{name}_sequence"]) | (control_seq > rows["sequence"][-1])
    reject_first(outside & (control_seq != 0), f"invalid {name} control sample", name)

def validate_tactile_feedback(rows: np.ndarray, channels) -> None:
    """只检查清零后读取的通道，时间为 0 的指尖尚无有效计数。"""
    for channel in channels:
        key = f"tactile_{channel}"
        clock = f"{key}_timestamp_ns"
        tactile_ns = rows[clock]
        require_raw((tactile_ns <= rows["timestamp_ns"][:, None]).all(), f"{clock} exceeds hand feedback time")

        # 连续发布的反馈里，每指要么是本次读取，要么沿用上一条读数及其时间。
        feedback_ns = rows["timestamp_ns"][1:, None]
        held = (tactile_ns[1:] != feedback_ns) & (tactile_ns[1:] != 0)
        require_raw((~held | (tactile_ns[1:] == tactile_ns[:-1])).all(), f"invalid {clock} history")
        if held.any():
            require_raw(np.array_equal(rows[key][1:][held], rows[key][:-1][held]), f"changed cached {key}")

        valid = valid_tactile_counts(rows[key])
        if channel == "dense":
            valid = valid.all(axis=-1)
        invalid = (tactile_ns != 0) & ~valid
        if invalid.any():
            row, finger = divmod(int(invalid.argmax()), tactile_ns.shape[1])
            finger_name = TACTILE_FINGER_ORDER.split(",")[finger]
            raise RawDataError(
                f"{key} outside SDK range at hand sequence {rows['sequence'][row]}, {finger_name}",
                device="hand", timestamp_ns=int(tactile_ns[row, finger]),
            )

def joint_samples(stream: np.ndarray, sequences: np.ndarray, *extra_fields: str) -> dict[str, np.ndarray]:
    """先选列再按序号取行，避免逐拍复制整帧分布力。"""
    rows = sequences - stream["sequence"][0]
    return {key: stream[key][rows] for key in ("qpos", "timestamp_ns", *extra_fields)}

def checked_joint_positions(
    name: str, samples: np.ndarray | dict[str, np.ndarray], ticks: int | np.ndarray,
) -> np.ndarray:
    """插值端点共用一个 Raw 拍号，批量反馈按行对应拍号。"""
    qpos = samples["qpos"]
    valid = robot_model.valid_feedback_positions(name, qpos)
    if not valid.all():
        row, joint = divmod(int(valid.argmin()), valid.shape[1])
        tick = int(ticks[row] if isinstance(ticks, np.ndarray) else ticks)
        stamp_ns = int(samples["timestamp_ns"][row])
        reason = (
            f"invalid_joint_feedback: Raw row {tick}, "
            f"{robot_model.JOINT_NAMES[name][joint]}={qpos[row, joint]} rad"
        )
        raise RawDataError(reason, tick=tick, device=name, timestamp_ns=stamp_ns)
    return qpos

def validate_cloud_source(rows: np.ndarray, camera: np.ndarray) -> None:
    """录制开始时可能仍缓存更早的点云。只核对文件中存在的原始相机帧。"""
    camera_rows = rows["sequence_id"] - camera["sequence"][0]
    recorded = (camera_rows >= 0) & (camera_rows < len(camera))
    indices = camera_rows[recorded]
    same_time = np.array_equal(rows["timestamp_ns"][recorded], camera["timestamp_ns"][indices])
    require_raw(
        same_time and (rows["available_ns"][recorded] >= camera["available_ns"][indices]).all(),
        "invalid cloud source",
    )
