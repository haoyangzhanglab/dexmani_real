"""Raw 字段、来源时钟与元数据编码。"""

from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.geometry import robot_model
from dexmani_real.robot.xhand import feedback

if TYPE_CHECKING:
    from pathlib import Path

    from dexmani_real.config.real import RealConfig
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

ROBOT_DATASET_SPECS: dict[str, tuple[tuple[int, ...], np.dtype]] = {
    # 无新提交的行以两组全 NaN 目标表示。
    **{column: ((len(JOINT_NAMES[device]),), np.dtype(np.float64)) for column, device in JOINT_DEVICE.items()},
    # 触觉保留校正后 SDK / 255，无法使用的指尖以 NaN 表示。
    "hand_contact": (feedback.TACTILE_AGGREGATE_SHAPE, np.dtype(np.float32)),
    "hand_tactile_force": (feedback.TACTILE_DENSE_SHAPE, np.dtype(np.float32)),
}

# 遥操作原始输入，与控制行对齐保存，不作为训练导出字段。
VR_DATASET_SPECS: dict[str, tuple[tuple[int, ...], np.dtype]] = {
    "vr_wrist_pos": ((3,), np.dtype(np.float64)),
    "vr_wrist_quat_wxyz": ((4,), np.dtype(np.float64)),
    "vr_landmarks": ((21, 3), np.dtype(np.float64)),
    **{
        f"vr_{part}{field}": ((), np.dtype(np.uint64))
        for part in ("", "wrist_", "landmarks_")
        for field in ("recv_ts_ns", "sequence_id")
    },
}

# 主机单调时钟，单位 ns。触觉以最老的指尖样本计时，缺指时为 0。
TIMING_ROW_DTYPE = np.dtype(
    [
        ("observation_ns", "<i8"),
        ("control_ns", "<i8"),
        ("arm_ns", "<i8"),
        ("hand_ns", "<i8"),
        ("tactile_aggregate_ns", "<i8"),
        ("tactile_dense_ns", "<i8"),
        ("camera_ns", "<i8"),
        ("camera_sequence", "<i8"),
        ("action_arm_publish_ns", "<i8"),
        ("action_hand_sdk_reply_ns", "<i8"),
    ]
)

CAMERA_TIMING_FIELDS = ("camera_ns", "camera_sequence")
CAMERA_TIMING_DTYPE = np.dtype([(name, TIMING_ROW_DTYPE[name]) for name in CAMERA_TIMING_FIELDS])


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


def robot_recording_parameters(runtime: RealConfig, *, action_mode: str) -> dict[str, dict[str, object]]:
    """归档设备配置和当前动作模式的控制参数，包含试次间使用的 HOME 设置。"""
    arm, hand = asdict(runtime.arm), asdict(runtime.hand)
    arm["home_qpos"] = np.asarray(runtime.arm.home_qpos, dtype=float).tolist()
    arm["homing"] = {name: float(value) for name, value in arm["homing"].items()}
    hand["home_qpos_deg"] = np.asarray(runtime.hand.home_qpos_deg, dtype=float).tolist()
    hand["home_tolerance_deg"] = float(runtime.hand.home_tolerance_deg)
    if runtime.hand.comm_type != "serial":
        hand.pop("baudrate")
    parameters = {"arm": arm, "hand": hand}
    if action_mode == "eef":
        parameters["motion"] = asdict(runtime.motion)
        parameters["environment"] = {
            "workspace": asdict(runtime.environment.workspace),
            "eef_workspace_tolerance_m": runtime.environment.eef_workspace_tolerance_m,
        }
    return parameters
