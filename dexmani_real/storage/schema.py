"""Raw 字段、来源时钟与元数据编码。"""

from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.configs.xhand import MAX_CRC_RETRIES
from dexmani_real.devices.hand import feedback
from dexmani_real.devices.vr.preprocessor import VR_DTYPE, VR_FIELDS
from dexmani_real.geometry import robot_model
from dexmani_real.geometry.camera import NATIVE_RGBD

if TYPE_CHECKING:
    from pathlib import Path

    from dexmani_real.geometry.camera import CameraSnapshot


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

# 视频使用微秒时间基，HDF5 保留原始纳秒。
RGB_TIME_BASE = Fraction(1, 1_000_000)
ACTION_SEMANTICS = {
    "arm_action_semantics": "q_goal_mailbox_published",
    "hand_action_semantics": "q_goal_sdk_write_acknowledged",
}
# 同一设备的实测和目标使用相同关节顺序，拼接顺序固定为臂、手。提交时间另存。
JOINT_NAMES = {"arm": robot_model.XARM7_JOINT_NAMES, "hand": robot_model.XHAND_SDK_JOINT_NAMES}
JOINT_COLUMNS = {"arm": ("arm_qpos", "action_arm_joint_target"), "hand": ("hand_qpos", "action_hand_joint_target")}
JOINT_DEVICE = {column: device for device, columns in JOINT_COLUMNS.items() for column in columns}
ACTION_TARGET_FIELDS = tuple(target for _, target in JOINT_COLUMNS.values())
# 与 timestamps/rows 同行。SDK 重试仍属于同一次目标提交。
ACTION_EVENT_DTYPE = np.dtype(
    [
        ("kind", "S7"),  # new / resend / wait
        ("sdk_codes", "<i4", (1 + MAX_CRC_RETRIES,)),  # 按写入顺序，未用位置填 -1
        ("hand_mapping", "S8"),
        ("sdk_started_ns", "<i8"),
        ("hand_confirmed_ns", "<i8"),
        ("overcurrent", "?"),
        ("overcurrent_joint_mask", "?", robot_model.HAND_JOINT_SHAPE),
    ]
)
TACTILE_DATASETS = {"aggregate": "hand_contact", "dense": "hand_tactile_force"}
TACTILE_FINGER_ORDER = "thumb,index,middle,ring,pinky"

# 主机单调时钟，单位 ns。触觉保留逐指时间，尚无采样的指尖为 0。
CAMERA_TIMING_FIELDS = ("camera_ns", "camera_sequence")
# 与 RawWriter 逐通道统计触觉来源的次序一致。
TIMING_FIELDS = (
    "observation_ns",
    "control_ns",
    "arm_ns",
    "hand_ns",
    *(f"tactile_{channel}_ns" for channel in TACTILE_DATASETS),
    *CAMERA_TIMING_FIELDS,
    "action_arm_publish_ns",
    "action_hand_sdk_reply_ns",
)
TIMING_ROW_DTYPE = np.dtype(
    [
        (name, "<i8", (feedback.FINGER_COUNT,)) if name.startswith("tactile_") else (name, "<i8")
        for name in TIMING_FIELDS
    ]
)
CAMERA_TIMING_DTYPE = np.dtype([(name, TIMING_ROW_DTYPE[name]) for name in CAMERA_TIMING_FIELDS])

# Raw 读写和批缓冲共用每行的形状与类型。深度图尺寸由相机决定。
BASE_DATASET_SPECS = {
    **{column: np.dtype((np.float64, (len(JOINT_NAMES[device]),))) for column, device in JOINT_DEVICE.items()},
    "hand_contact": np.dtype((np.float32, feedback.TACTILE_AGGREGATE_SHAPE)),
    "hand_tactile_force": np.dtype((np.float32, feedback.TACTILE_DENSE_SHAPE)),
    "timestamps/rows": TIMING_ROW_DTYPE,
    "timestamps/rgbd": np.dtype([("rgb_ns", "<i8"), ("depth_ns", "<i8")]),
    "events": ACTION_EVENT_DTYPE,
}
# 只记录腕部和关键点各自的设备来源，重连代数和共享缓冲区序号只用于在线控制。
VR_DATASET_SPECS = {f"vr_{name}": VR_DTYPE[name] for name, *_ in VR_FIELDS}
NORMAL_ENDINGS = ("operator", "quit", "duration_complete")


def dataset_path(name: str) -> str:
    if name.startswith("timestamps/") or name == "events":
        return name
    group = "actions" if name in ACTION_TARGET_FIELDS else "observations"
    return f"{group}/{name}"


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


def rgb_pts(elapsed_ns: int) -> int:
    """相对首帧的时间就近取整到微秒，避免逐帧舍入累积误差。"""
    return (elapsed_ns + 500) // 1000


def tactile_calibration_flags(metadata: dict) -> dict[str, bool | None]:
    """复校结果与实际偏置独立记录。回执丢失时设备明确给出 bias_applied=None。"""
    return {key: metadata[key] for key in ("calibrated", "bias_applied")}


def camera_metadata(camera: CameraSnapshot) -> dict[str, str | float | list[float]]:
    values: dict[str, str | float | list[float]] = {
        "camera_serial": camera.serial,
        "camera_payload_mode": "rgb" if camera.depth is None else NATIVE_RGBD,
    }
    streams = {"color": camera.color}
    if camera.depth is not None:
        streams["depth"] = camera.depth.intrinsics
        values["depth_scale"] = camera.depth.scale_m
        values["camera_T_color_from_depth"] = camera.depth.T_color_from_depth.reshape(-1).tolist()
    for name, k in streams.items():
        values[f"camera_{name}_width"] = k.width
        values[f"camera_{name}_height"] = k.height
        values[f"camera_{name}_intrinsics"] = k.matrix().reshape(-1).tolist()
        values[f"camera_{name}_distortion_model"] = k.distortion_model
        values[f"camera_{name}_distortion_coeffs"] = list(k.distortion_coeffs)
    if camera.T_xarm_base_from_color is not None:
        values["camera_T_xarm_base_from_color"] = camera.T_xarm_base_from_color.reshape(-1).tolist()
    return values


def row_ranges(mask: np.ndarray, start: int = 0) -> list[list[int]]:
    """将单个连续段的布尔掩码还原为 Raw 左闭右开行区间。"""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return (start + edges.reshape(-1, 2)).tolist()


def selected_ranges(segments, keep):
    """只在原段内切分。剔除中间一行不能让前后两拍变成相邻示范。"""
    return [span for start, end in segments for span in row_ranges(keep[start:end], start)]
