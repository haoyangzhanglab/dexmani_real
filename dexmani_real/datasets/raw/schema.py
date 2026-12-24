import json
from collections.abc import Collection
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Literal

import numpy as np

from dexmani_real.actions import ACTION_DIMS, ActionRequest
from dexmani_real.kinematics import robot_model
from dexmani_real.observations.snapshot import CLOUD_DTYPE, RGBD_FRAME_FIELDS, VR_DTYPE
from dexmani_real.robots.commands import ARM_RECEIPT_FIELDS, CommandSubmission, HandHold
from dexmani_real.robots.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE, WARNING_DTYPE
from dexmani_real.utils import fields, reject_if, require
from dexmani_real.utils.shared_memory import SAMPLE_HEADER


class RawDataError(ValueError):
    """输入 Raw 不满足完整示教的数据契约。"""


require_raw = partial(require, error=RawDataError)


@contextmanager
def raw_input():
    """只转换读取、解析 Raw 时的输入错误。计算、写入和磁盘故障仍向外传播。"""
    try:
        yield
    except RawDataError:
        raise
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise RawDataError(str(exc)) from exc


CollectionSource = Literal["teleop", "policy_rollout", "dagger_intervention"]

# 同一设备的实测和目标使用相同关节顺序，拼接顺序固定为臂、手。提交时间另存。
JOINT_NAMES = {"arm": robot_model.XARM7_JOINT_NAMES, "hand": robot_model.XHAND_SDK_JOINT_NAMES}
TACTILE_FINGER_ORDER = "thumb,index,middle,ring,pinky"
NORMAL_ENDINGS = ("operator", "quit", "duration_complete")
CAMERA_TIMING_DTYPE = np.dtype([("camera_ns", "i8"), ("camera_sequence", "i8")])
EVENT_DTYPE = np.dtype([("timestamp_ns", "i8"), ("tick", "i8"), ("name", "S48")])
SDK_SLOTS = 2  # Raw v2 固定列宽，单次写入只使用第一列。
COMMAND_DTYPE = np.dtype(
    fields("command_id tick", "i8")
    + fields("source kind", "S10")
    + fields("request_slot action_index", "i8")
    + [("hand_mapping", "S8"), ("stage", "S32")]
    + fields("attempt_ns submit_by_ns arm_expires_ns arm_published_ns", "i8")
    + ARM_RECEIPT_FIELDS
    + fields("arm_feedback_ns arm_feedback_sequence previous_command_id", "i8")
    + fields("previous_arm_error_rad arm_error_rad arm_target", "f8", robot_model.ARM_DOF)
    + [("hand_target", "f8", robot_model.HAND_DOF)]
    + fields("hand_request_id hand_feedback_ns hand_confirmed_ns", "i8")
    + fields("sdk_started_ns sdk_reply_ns", "i8", SDK_SLOTS)
    + [("sdk_codes", "i4", SDK_SLOTS), ("request", "f8", max(ACTION_DIMS.values()))]
    + [("request_size", "i1"), ("overcurrent", "?")]
)


@dataclass(frozen=True, slots=True)
class RecordedCommand:
    """保持没有动作请求，仍需保留真实提交时刻以截断训练窗口。"""

    tick: int
    attempt: CommandSubmission | HandHold
    request: ActionRequest | None = None


def interruption_reason(source: dict) -> str | None:
    file_end, final = source["termination_reason"], source["final_termination_reason"]
    truncated, failed = source["recording_truncated_reason"], source["has_submission_failure_report"]
    stages = source["error_stages"]
    if file_end in NORMAL_ENDINGS and final in NORMAL_ENDINGS and not truncated and not failed and not stages:
        return None
    return (
        f"interrupted or unverified Raw (file={file_end}, final={final}, "
        f"truncated={truncated}, submission_failure={failed}, errors={stages})"
    )


def termination_reason(reason: object, path) -> str:
    if not isinstance(reason, str) or not reason or reason == "recording_incomplete":
        raise RawDataError(f"Raw {path}: invalid termination_reason {reason!r}")
    return reason


def validate_task_label(task_label) -> None:
    if not isinstance(task_label, str) or not task_label.strip() or "\0" in task_label:
        raise ValueError("task_label must be a non-empty string without NUL")


def numeric_metadata_scalar(meta, key):
    value = np.asarray(meta[key])
    require_raw(not value.ndim and value.dtype.kind in "fiu", f"Raw metadata {key}: expected numeric scalar")
    return float(value)


def json_metadata(meta, key: str):
    value = meta[key]
    require_raw(isinstance(value, (str, bytes)), f"Raw metadata {key}: expected JSON text")
    return json.loads(value)


# 触觉载荷大，读取时只选实际使用的通道。其余字段按设备发布时的类型与维度核对。
STREAM_DTYPES = {"arm": ARM_STATE_DTYPE, "hand": HAND_STATE_DTYPE, "overcurrent": WARNING_DTYPE}
STREAM_DTYPES.update(camera=RGBD_FRAME_FIELDS, vr=VR_DTYPE, cloud=CLOUD_DTYPE)


def stream_columns(name: str, dtype: np.dtype, tactile: Collection[str]) -> list[str]:
    expected = np.dtype([*SAMPLE_HEADER, *STREAM_DTYPES[name].descr])
    columns = []
    for key in expected.names or ():
        if key.startswith("tactile_") and key not in tactile:
            continue
        require_raw(key in (dtype.names or ()) and dtype[key] == expected[key], f"invalid {name}.{key} layout")
        if key != "object_pointcloud":
            columns.append(key)
    return columns


def validate_timing(name: str, rows: np.ndarray, ticks: np.ndarray) -> None:
    """来源时间可重复。序号从 1 开始，0 只表示本拍尚未收到任何样本。"""
    if not len(rows):
        if name == "overcurrent":
            return
        raise RawDataError(f"empty {name} stream")
    sequence = rows["sequence"]
    stamps = rows["recv_ts_ns" if name == "vr" else "timestamp_ns"].astype(np.int64)
    available = rows["available_ns"]
    require_raw(sequence[0] > 0 and (np.diff(sequence) == 1).all(), f"invalid {name} sequence")
    for values in (stamps, available):
        require_raw(values[0] > 0 and (values[1:] >= values[:-1]).all(), f"invalid {name} timestamps")
    require_raw((stamps <= available).all(), f"{name}: published before sample")
    if name == "overcurrent":
        # 告警是异步事件，不随每拍冻结。请求编号为 0 表示独立采样期间发现。
        reject_if((rows["request_id"] < 0).any(), "invalid overcurrent event", RawDataError)
        return
    latest = ticks[name + "_sequence"]
    require_raw(
        (np.diff(latest) >= 0).all() and latest[0] >= sequence[0] and latest[-1] <= sequence[-1],
        f"invalid {name} tick index",
    )
    require_raw(
        (available[latest - sequence[0]] <= ticks["cutoff_ns"]).all(), f"{name} samples outside recorded tick cutoff"
    )


def validate_joint_feedback(name: str, rows: np.ndarray, ticks: np.ndarray, metadata) -> None:
    names = json_metadata(metadata, f"{name}_joint_names")
    if metadata["joint_units"] != "rad" or names != list(JOINT_NAMES[name]):
        raise RawDataError(f"invalid {name} joint order or units")
    # 求解用的实测可以晚于冻结时刻。没有进入求解的等待拍允许没有实测序号。
    control = ticks[f"control_{name}_sequence"]
    outside = (control < ticks[f"{name}_sequence"]) | (control > rows["sequence"][-1])
    require_raw(not (outside & (control != 0)).any(), f"invalid {name} control sample")
    if name == "hand":
        # 各指可以沿用更早的值，但不能带入查询之后才获得的触觉。
        for field in rows.dtype.names or ():
            if not (field.startswith("tactile_") and field.endswith("_timestamp_ns")):
                continue
            if (rows[field] > rows["timestamp_ns"][:, None]).any():
                raise RawDataError(f"{field} exceeds hand feedback time")


def validate_cloud_source(rows: np.ndarray, camera: np.ndarray) -> None:
    """录制开始时可能仍缓存更早的点云。只核对文件中存在的原始相机帧。"""
    source = rows["sequence_id"] - camera["sequence"][0]
    match = (source >= 0) & (source < len(camera))
    frames = camera[source[match]]
    same = np.array_equal(rows["timestamp_ns"][match], frames["timestamp_ns"])
    require_raw(same and (rows["available_ns"][match] >= frames["available_ns"]).all(), "invalid cloud source")


def read_cloud_rows(dataset, indices):
    if np.ndim(indices) == 0:
        return dataset[int(indices)]
    # h5py 要求排序且不重复，反向索引恢复请求顺序及重复帧。
    unique, inverse = np.unique(indices, return_inverse=True)
    selected = dataset[unique] if len(unique) else dataset[:0]
    return selected[inverse.reshape(indices.shape)]
