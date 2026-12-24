"""Raw 字段、来源时钟与元数据编码。"""

from __future__ import annotations

import json
from collections.abc import Collection
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.actions import ACTION_DIMS, ActionRequest
from dexmani_real.configs.real import MAX_CRC_RETRIES
from dexmani_real.kinematics import robot_model
from dexmani_real.observations.snapshot import CLOUD_DTYPE, RGBD_FRAME_FIELDS, VR_DTYPE
from dexmani_real.robots.commands import ARM_RECEIPT_FIELDS
from dexmani_real.robots.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE, WARNING_DTYPE
from dexmani_real.utils.shared_memory import SAMPLE_HEADER

if TYPE_CHECKING:
    from pathlib import Path

    from dexmani_real.robots.commands import CommandSubmission, HandHold


class RawDataError(ValueError):
    """输入 Raw 不满足完整示教的数据契约。"""


def require_raw(valid, message):
    if not valid:
        raise RawDataError(message)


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
JOINT_COLUMNS = {"arm": ("arm_qpos", "action_arm_joint_target"), "hand": ("hand_qpos", "action_hand_joint_target")}
TACTILE_FINGER_ORDER = "thumb,index,middle,ring,pinky"
NORMAL_ENDINGS = ("operator", "quit", "duration_complete")
CAMERA_TIMING_DTYPE = np.dtype([("camera_ns", "i8"), ("camera_sequence", "i8")])
EVENT_DTYPE = np.dtype([("timestamp_ns", "i8"), ("tick", "i8"), ("name", "S48")])
COMMAND_DTYPE = np.dtype(
    [
        ("command_id", "i8"),
        ("tick", "i8"),
        ("source", "S10"),
        ("kind", "S10"),
        ("request_slot", "i8"),
        ("action_index", "i8"),
        ("hand_mapping", "S8"),
        ("stage", "S32"),
        *((k, "i8") for k in ("attempt_ns", "submit_by_ns", "arm_expires_ns", "arm_published_ns")),
        *ARM_RECEIPT_FIELDS,
        *((k, "i8") for k in ("arm_feedback_ns", "arm_feedback_sequence", "previous_command_id")),
        *((k, "f8", robot_model.ARM_DOF) for k in ("previous_arm_error_rad", "arm_error_rad", "arm_target")),
        ("hand_target", "f8", robot_model.HAND_DOF),
        *((k, "i8") for k in ("hand_request_id", "hand_feedback_ns", "hand_confirmed_ns")),
        ("sdk_started_ns", "i8", MAX_CRC_RETRIES + 1),
        ("sdk_reply_ns", "i8", MAX_CRC_RETRIES + 1),
        ("sdk_codes", "i4", MAX_CRC_RETRIES + 1),
        ("request", "f8", max(ACTION_DIMS.values())),
        ("request_size", "i1"),
        ("overcurrent", "?"),
    ]
)


@dataclass(frozen=True, slots=True)
class RecordedCommand:
    """保持没有动作请求，仍需保留真实提交时刻以截断训练窗口。"""

    tick: int
    attempt: CommandSubmission | HandHold
    request: ActionRequest | None = None


def interruption_reason(source: dict) -> str | None:
    """回放和导出共用同一份中断判定。"""
    file_end, final = source["termination_reason"], source["final_termination_reason"]
    truncated = source["recording_truncated_reason"]
    failed = source["has_submission_failure_report"]
    stages = source["error_stages"]
    if file_end in NORMAL_ENDINGS and final in NORMAL_ENDINGS and not truncated and not failed and not stages:
        return None
    return (
        f"interrupted or unverified Raw (file={file_end}, final={final}, "
        f"truncated={truncated}, submission_failure={failed}, errors={stages})"
    )


def termination_reason(reason: object, path: Path) -> str:
    if not isinstance(reason, str) or not reason or reason == "recording_incomplete":
        raise RawDataError(f"Raw {path}: invalid termination_reason {reason!r}")
    return reason


def validate_task_label(task_label) -> None:
    if not isinstance(task_label, str) or not task_label.strip() or "\0" in task_label:
        raise ValueError("task_label must be a non-empty string without NUL")


def numeric_metadata_scalar(meta, key):
    value = np.asarray(meta[key])
    if value.ndim or value.dtype.kind not in "fiu":
        raise RawDataError(f"Raw metadata {key}: expected numeric scalar")
    return float(value)


def json_metadata(meta, key: str):
    value = meta[key]
    if isinstance(value, (str, bytes)):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RawDataError(f"Raw metadata {key}: invalid JSON") from exc
    raise RawDataError(f"Raw metadata {key}: expected JSON text")


# 触觉载荷大，读取时只选实际使用的通道。其余字段按设备发布时的类型与维度核对。
STREAM_DTYPES = {
    "arm": ARM_STATE_DTYPE,
    "hand": HAND_STATE_DTYPE,
    "camera": RGBD_FRAME_FIELDS,
    "vr": VR_DTYPE,
    "cloud": CLOUD_DTYPE,
    "overcurrent": WARNING_DTYPE,
}


def stream_columns(name: str, dtype: np.dtype, tactile: Collection[str]) -> list[str]:
    """核对 v2 实际使用的字段。点云只缓存时间与来源，载荷按需读取。"""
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
    if (
        sequence[0] <= 0
        or (np.diff(sequence) != 1).any()
        or (stamps <= 0).any()
        or (stamps[1:] < stamps[:-1]).any()
        or (stamps > available).any()
        or (available[1:] < available[:-1]).any()
    ):
        raise RawDataError(f"invalid {name} sequence or timestamps")
    if name == "overcurrent":
        # 告警是异步事件，不随每拍冻结。请求编号为 0 表示独立采样期间发现。
        if (rows["request_id"] < 0).any():
            raise RawDataError("invalid overcurrent event")
        return

    latest = ticks[name + "_sequence"]
    if (
        (latest[1:] < latest[:-1]).any()
        or latest[0] < sequence[0]
        or latest[-1] > sequence[-1]
        or (available[latest - sequence[0]] > ticks["cutoff_ns"]).any()
    ):
        raise RawDataError(f"{name} samples outside recorded tick cutoff")


def validate_joint_feedback(name: str, rows: np.ndarray, ticks: np.ndarray, metadata) -> None:
    names = json_metadata(metadata, f"{name}_joint_names")
    if metadata["joint_units"] != "rad" or names != list(JOINT_NAMES[name]):
        raise RawDataError(f"invalid {name} joint order or units")
    # 求解用的实测可以晚于冻结时刻。没有进入求解的等待拍允许没有实测序号。
    control = ticks[f"control_{name}_sequence"]
    outside = (control < ticks[f"{name}_sequence"]) | (control > rows["sequence"][-1])
    if (outside & (control != 0)).any():
        raise RawDataError(f"invalid {name} control sample")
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
    if (
        not np.array_equal(rows["timestamp_ns"][match], frames["timestamp_ns"])
        or (rows["available_ns"][match] < frames["available_ns"]).any()
    ):
        raise RawDataError("object_pointcloud timestamp disagrees with camera source")


def read_cloud_rows(dataset, indices):
    if np.ndim(indices) == 0:
        return dataset[int(indices)]
    if indices.ndim == 1 and len(indices) and (np.diff(indices) == 1).all():
        return dataset[indices[0] : indices[-1] + 1]
    unique, inverse = np.unique(indices, return_inverse=True)
    if len(unique) and unique[-1] - unique[0] + 1 == len(unique):
        selected = dataset[unique[0] : unique[-1] + 1]
    else:
        selected = dataset[unique] if len(unique) else dataset[:0]
    return selected[inverse.reshape(indices.shape)]
