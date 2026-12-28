import json
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from typing import Literal
import numpy as np
from dexmani_real.actions import ACTION_DIMS
from dexmani_real.kinematics import robot_model
from dexmani_real.observations.snapshot import CLOUD_DTYPE, RGBD_FRAME_FIELDS, VR_DTYPE
from dexmani_real.robots.commands import ARM_RECEIPT_FIELDS
from dexmani_real.robots.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE, WARNING_DTYPE
from dexmani_real.utils import fields, reject_if, require
from dexmani_real.utils.shared_memory import sample_dtype

class RawDataError(ValueError):
    """一轮数据自身的错误。写盘、程序和系统故障单独上抛。"""

    def __init__(self, reason, *, tick=None, device=None, timestamp_ns=None):
        super().__init__(reason)
        self.tick, self.device, self.timestamp_ns = tick, device, timestamp_ns

require_raw = partial(require, error=RawDataError)

def reject_first(mask, reason, device, *, stamps=None, ticks=None):
    if mask.any():
        i = int(mask.argmax())
        stamp = None if stamps is None else int(stamps[i])
        tick = i if ticks is None else int(ticks[i])
        raise RawDataError(reason, tick=tick, device=device, timestamp_ns=stamp)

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
CollectionSource = Literal["teleop", "policy_rollout", "dagger_intervention"]

# 同一设备的实测和目标使用相同关节顺序，拼接顺序固定为臂、手。提交时间另存。
JOINT_NAMES = {"arm": robot_model.XARM7_JOINT_NAMES, "hand": robot_model.XHAND_SDK_JOINT_NAMES}
TACTILE_FINGER_ORDER = "thumb,index,middle,ring,pinky"
NORMAL_ENDINGS = ("operator", "quit", "duration_complete")
EVENT_DTYPE = np.dtype([("timestamp_ns", "i8"), ("tick", "i8"), ("name", "S48")])
COMMAND_DTYPE = np.dtype([
    *fields("command_id tick", "i8"),
    *fields("source kind", "S10"),
    *fields("request_slot action_index", "i8"),
    ("hand_mapping", "S8"), ("stage", "S32"),
    *fields("attempt_ns submit_by_ns arm_expires_ns arm_published_ns", "i8"),
    *ARM_RECEIPT_FIELDS,
    *fields("arm_feedback_ns arm_feedback_sequence", "i8"),
    ("arm_target", "f8", robot_model.ARM_DOF),
    ("hand_target", "f8", robot_model.HAND_DOF),
    *fields("hand_request_id hand_feedback_ns hand_confirmed_ns", "i8"),
    *fields("sdk_started_ns sdk_reply_ns", "i8"),
    ("sdk_code", "i4"),
    ("request", "f8", max(ACTION_DIMS.values())),
    ("request_size", "i1"),
    ("overcurrent", "?"),
])

def interruption_reason(source: dict) -> str | None:
    reason, detail = source["termination_reason"], source.get("termination_details")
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

def json_metadata(meta, key: str):
    value = meta[key]
    require_raw(isinstance(value, (str, bytes)), f"Raw metadata {key}: expected JSON text")
    return json.loads(value)

# 相机像素另存为视频和深度数组，帧表只保留时钟和帧号。
STREAM_DTYPES = {
    "arm": sample_dtype(ARM_STATE_DTYPE),
    "hand": sample_dtype(HAND_STATE_DTYPE),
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

    sequence, available = rows["sequence"], rows["available_ns"]
    stamps = rows["recv_ts_ns" if name == "vr" else "timestamp_ns"].astype(np.int64)
    require_raw(sequence[0] > 0 and (np.diff(sequence) == 1).all(), f"invalid {name} sequence")
    for values in (stamps, available):
        require_raw(values[0] > 0 and (values[1:] >= values[:-1]).all(), f"invalid {name} timestamps")
    require_raw((stamps <= available).all(), f"{name}: published before sample")
    if name == "overcurrent":
        # 独立采样的异步告警没有对应请求，编号为 0。
        reject_if((rows["request_id"] < 0).any(), "invalid overcurrent event", RawDataError)
        return

    latest = ticks[name + "_sequence"]
    invalid = (latest < sequence[0]) | (latest > sequence[-1]) | np.r_[False, np.diff(latest) < 0]
    reject_first(invalid, f"invalid {name} tick index", name)
    visible = available[latest - sequence[0]]
    reject_first(visible > ticks["cutoff_ns"], f"{name} samples outside recorded tick cutoff", name, stamps=visible)

def validate_joint_feedback(name: str, rows: np.ndarray, ticks: np.ndarray, metadata) -> None:
    names = json_metadata(metadata, f"{name}_joint_names")
    require_raw(metadata["joint_units"] == "rad" and names == list(JOINT_NAMES[name]), f"invalid {name} joint metadata")

    # 求解可使用冻结后的实测。未进入求解的等待拍允许序号为 0。
    control = ticks[f"control_{name}_sequence"]
    outside = (control < ticks[f"{name}_sequence"]) | (control > rows["sequence"][-1])
    reject_first(outside & (control != 0), f"invalid {name} control sample", name)

    # 各指可沿用旧值，但不能使用查询之后才获得的触觉。
    for field in rows.dtype.names:
        if field.startswith("tactile_") and field.endswith("_timestamp_ns"):
            require_raw((rows[field] <= rows["timestamp_ns"][:, None]).all(), f"{field} exceeds hand feedback time")

def checked_joint_positions(name: str, samples: np.ndarray, tick_at: Callable[[int], int]) -> np.ndarray:
    """仅校验调用方选中的实测，出错时才从样本行定位 Raw 控制拍。"""
    qpos = samples["qpos"]
    valid = robot_model.valid_feedback_positions(name, qpos)
    if not valid.all():
        row, joint = divmod(int(valid.argmin()), valid.shape[1])
        tick, stamp = int(tick_at(row)), int(samples["timestamp_ns"][row])
        reason = f"invalid_joint_feedback: Raw row {tick}, {JOINT_NAMES[name][joint]}={qpos[row, joint]} rad"
        raise RawDataError(reason, tick=tick, device=name, timestamp_ns=stamp)
    return qpos

def validate_cloud_source(rows: np.ndarray, camera: np.ndarray) -> None:
    """录制开始时可能仍缓存更早的点云。只核对文件中存在的原始相机帧。"""
    source = rows["sequence_id"] - camera["sequence"][0]
    match = (source >= 0) & (source < len(camera))
    frames = camera[source[match]]
    same = np.array_equal(rows["timestamp_ns"][match], frames["timestamp_ns"])
    require_raw(same and (rows["available_ns"][match] >= frames["available_ns"]).all(), "invalid cloud source")
