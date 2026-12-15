"""Raw 字段、来源时钟与元数据编码。"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.geometry import robot_model
from dexmani_real.robot.xhand import feedback
from dexmani_real.sensors.vr import VR_DTYPE, VR_FIELDS

if TYPE_CHECKING:
    from pathlib import Path

    from dexmani_real.geometry.camera import CameraSnapshot


class RawDataError(ValueError):
    """输入 Raw 不满足完整示教的数据契约。"""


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
TACTILE_DATASETS = {"aggregate": "hand_contact", "dense": "hand_tactile_force"}
TACTILE_FINGER_ORDER = "thumb,index,middle,ring,pinky"

# 每个 dtype 同时描述单帧的形状和元素类型，供 HDF5 列和批缓冲共用。
ROBOT_DATASET_SPECS = {
    **{column: np.dtype((np.float64, (len(JOINT_NAMES[device]),))) for column, device in JOINT_DEVICE.items()},
    "hand_contact": np.dtype((np.float32, feedback.TACTILE_AGGREGATE_SHAPE)),
    "hand_tactile_force": np.dtype((np.float32, feedback.TACTILE_DENSE_SHAPE)),
}

# 重连代数只用于在线跟踪。整包序号由共享环返回，腕和手的序号来自接收端。
VR_DATASET_SPECS = {f"vr_{name}": VR_DTYPE[name] for name, *_ in VR_FIELDS}
VR_DATASET_SPECS["vr_sequence_id"] = np.dtype(np.uint64)

# 主机单调时钟，单位 ns。触觉以最老的指尖样本计时，缺指时为 0。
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
TIMING_ROW_DTYPE = np.dtype([(name, "<i8") for name in TIMING_FIELDS])
CAMERA_TIMING_DTYPE = np.dtype([(name, TIMING_ROW_DTYPE[name]) for name in CAMERA_TIMING_FIELDS])


def validate_segment_starts(starts: np.ndarray, num_frames: int, path: str | Path) -> None:
    """Raw 和跟踪标注使用相同的连续段起点，首段从第 0 行开始。"""
    if starts.ndim != 1 or starts.dtype != np.int64:
        raise RawDataError(f"{path}: expected 1-D int64 segment_starts")
    if not starts.size or starts[0] != 0 or np.any(starts[1:] <= starts[:-1]) or starts[-1] >= num_frames:
        raise RawDataError(f"{path}: invalid segment_starts")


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


def camera_metadata(camera: CameraSnapshot) -> dict[str, object]:
    color = camera.color
    values: dict[str, object] = {
        "camera_serial": camera.serial,
        "camera_payload_mode": "rgb" if camera.depth_scale_m is None else "depth_to_color_aligned_rgbd",
        "camera_color_width": color.width,
        "camera_color_height": color.height,
        "camera_color_intrinsics": color.matrix().reshape(-1).tolist(),
        "camera_color_distortion_model": color.distortion_model,
        "camera_color_distortion_coeffs": list(color.distortion_coeffs),
    }
    if camera.depth_scale_m is not None:
        values["depth_scale"] = camera.depth_scale_m
    if camera.T_xarm_base_from_color is not None:
        values["camera_T_xarm_base_from_color"] = camera.T_xarm_base_from_color.reshape(-1).tolist()
    return values
