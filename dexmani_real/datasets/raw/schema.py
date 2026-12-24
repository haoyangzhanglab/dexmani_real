"""Raw 字段、来源时钟与元数据编码。"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.actions import ACTION_DIMS, ActionRequest
from dexmani_real.configs.devices.xhand import MAX_CRC_RETRIES
from dexmani_real.kinematics import robot_model
from dexmani_real.robots.commands import ARM_RECEIPT_FIELDS, HandHold

if TYPE_CHECKING:
    from pathlib import Path

    from dexmani_real.robots.commands import CommandSubmission


class RawDataError(ValueError):
    """输入 Raw 不满足完整示教的数据契约。"""


@contextmanager
def raw_input():
    """只转换读取、解析 Raw 时的输入错误。计算、写入和磁盘故障仍向外传播。"""
    try:
        yield
    except RawDataError:
        raise
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise RawDataError(str(exc)) from exc


RecordingSource = Literal["policy_rollout", "dagger_intervention"]
CollectionSource = Literal["teleop", RecordingSource]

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
        ("attempt_ns", "i8"),
        ("submit_by_ns", "i8"),
        ("arm_expires_ns", "i8"),
        ("arm_published_ns", "i8"),
        *ARM_RECEIPT_FIELDS,
        ("arm_feedback_ns", "i8"),
        ("arm_feedback_sequence", "i8"),
        ("previous_command_id", "i8"),
        ("previous_arm_error_rad", "f8", robot_model.ARM_DOF),
        ("arm_error_rad", "f8", robot_model.ARM_DOF),
        ("arm_target", "f8", robot_model.ARM_DOF),
        ("hand_target", "f8", robot_model.HAND_DOF),
        ("hand_request_id", "i8"),
        ("hand_feedback_ns", "i8"),
        ("hand_confirmed_ns", "i8"),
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

    @property
    def source(self) -> str:
        return self.request.source if self.request is not None else "hold"

    @property
    def kind(self) -> str:
        if self.request is not None:
            return "resend" if self.request.resend else "new"
        return "hand_hold" if isinstance(self.attempt, HandHold) else "arm_hold"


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
    """HDF5 允许同一个属性保存数值或数组。损坏的属性只淘汰所属的 Raw。"""
    value = meta[key]
    if isinstance(value, (str, bytes)):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RawDataError(f"Raw metadata {key}: invalid JSON") from exc
    raise RawDataError(f"Raw metadata {key}: expected JSON text")
