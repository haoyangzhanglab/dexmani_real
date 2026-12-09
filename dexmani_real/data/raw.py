"""Raw 字段、来源时钟与元数据编码。"""

from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.robot.model import (
    ARM_JOINT_SHAPE,
    HAND_JOINT_SHAPE,
    HAND_TACTILE_FORCE_SHAPE,
    HAND_TACTILE_SUM_SHAPE,
)

if TYPE_CHECKING:
    from pathlib import Path

    from dexmani_real.config.real import RealConfig
    from dexmani_real.geometry.camera import CameraSnapshot


class RawDataError(ValueError):
    """输入 Raw 不满足完整示教的数据契约。"""


RGB_TIME_BASE = Fraction(1, 1_000_000_000)
ACTION_SEMANTICS = {
    "arm_action_semantics": "q_goal_mailbox_published",
    "hand_action_semantics": "q_goal_sdk_write_acknowledged",
}
ACTION_TARGET_FIELDS = ("action_arm_joint_target", "action_hand_joint_target")
TACTILE_FINGER_ORDER = "thumb,index,middle,ring,pinky"


ROBOT_DATASET_SPECS: dict[str, tuple[tuple[int, ...], np.dtype]] = {
    "arm_qpos": (ARM_JOINT_SHAPE, np.dtype(np.float64)),
    "hand_qpos": (HAND_JOINT_SHAPE, np.dtype(np.float64)),
    # 触觉保留校正后 SDK / 255，无法使用的指尖以 NaN 表示。
    "hand_contact": (HAND_TACTILE_SUM_SHAPE, np.dtype(np.float32)),
    "hand_tactile_force": (HAND_TACTILE_FORCE_SHAPE, np.dtype(np.float32)),
    # 无新提交的观测行以两组全 NaN 目标表示。
    "action_arm_joint_target": (ARM_JOINT_SHAPE, np.dtype(np.float64)),
    "action_hand_joint_target": (HAND_JOINT_SHAPE, np.dtype(np.float64)),
}


# 遥操作原始输入，与控制行对齐保存，不作为训练导出字段。
VR_DATASET_SPECS: dict[str, tuple[tuple[int, ...], np.dtype]] = {
    "vr_wrist_pos": ((3,), np.dtype(np.float64)),
    "vr_wrist_quat_wxyz": ((4,), np.dtype(np.float64)),
    "vr_landmarks": ((21, 3), np.dtype(np.float64)),
    "vr_recv_ts_ns": ((), np.dtype(np.uint64)),
    "vr_sequence_id": ((), np.dtype(np.uint64)),
    "vr_wrist_recv_ts_ns": ((), np.dtype(np.uint64)),
    "vr_wrist_sequence_id": ((), np.dtype(np.uint64)),
    "vr_landmarks_recv_ts_ns": ((), np.dtype(np.uint64)),
    "vr_landmarks_sequence_id": ((), np.dtype(np.uint64)),
}


# 时间字段单位 ns，保留主机单调时钟的查询/接收时间，不代表同步硬件采样。
# 触觉时间为最老的指尖来源时间，缺少任何指尖时为 0。
TIMING_ROW_DTYPE = np.dtype(
    [
        (name, np.dtype("<i8"))
        for name in (
            "observation_ns",
            "control_ns",
            "arm_ns",
            "hand_ns",
            "tactile_aggregate_ns",
            "tactile_dense_ns",
            "camera_ns",
            "camera_sequence",
            "action_arm_publish_ns",
            "action_hand_sdk_reply_ns",
        )
    ]
)

CAMERA_TIMING_FIELDS = ("camera_ns", "camera_sequence")
CAMERA_TIMING_DTYPE = np.dtype([(name, TIMING_ROW_DTYPE[name]) for name in CAMERA_TIMING_FIELDS])


def termination_reason(reason: object, path: Path) -> str:
    if not isinstance(reason, str) or not reason or reason == "recording_incomplete":
        raise RawDataError(f"Raw {path}: invalid termination_reason {reason!r}")
    return reason


def validate_task_label(task_label) -> None:
    if (
        not isinstance(task_label, str)
        or not task_label.strip()
        or "\0" in task_label
    ):
        raise ValueError("task_label must be a non-empty string without NUL")


def encode_raw_row(row, submitted_command):
    arm, hand = row.arm[0], row.hand[0]
    if submitted_command is None:
        arm_target = np.full(ARM_JOINT_SHAPE, np.nan)
        hand_target = np.full(HAND_JOINT_SHAPE, np.nan)
    else:
        arm_target, hand_target = submitted_command.arm_qpos, submitted_command.hand_qpos
        if arm_target is None or hand_target is None:
            raise ValueError("Raw action requires a complete arm and hand target")
    return {
        "arm_qpos": arm["qpos"],
        "hand_qpos": hand["qpos"],
        "hand_contact": hand["tactile_aggregate"],
        "hand_tactile_force": hand["tactile_dense"],
        "action_arm_joint_target": arm_target,
        "action_hand_joint_target": hand_target,
    }


def encode_timing_row(row, action_timing):
    hand = row.hand
    return (
        int(row.observation_timestamp_ns),
        int(row.control_timestamp_ns),
        int(row.arm["timestamp_ns"][0]),
        int(hand["timestamp_ns"][0]),
        int(hand["tactile_aggregate_timestamp_ns"][0].min()),
        int(hand["tactile_dense_timestamp_ns"][0].min()),
        int(row.camera["timestamp_ns"]),
        int(row.camera["ring_sequence"]),
        *action_timing,
    )


def camera_metadata(camera: CameraSnapshot) -> dict[str, object]:
    color = camera.color
    values: dict[str, object] = {
        "camera_payload_mode": "rgb" if camera.depth_scale_m is None else "depth_to_color_aligned_rgbd",
        "camera_color_width": color.width,
        "camera_color_height": color.height,
        "camera_color_intrinsics": color.matrix().reshape(-1).tolist(),
        "camera_color_distortion_model": color.distortion_model,
        "camera_color_distortion_coeffs": list(color.distortion_coeffs),
    }
    if camera.serial is not None:
        values["camera_serial"] = camera.serial
    if camera.depth_scale_m is not None:
        values["depth_scale"] = camera.depth_scale_m
    if camera.T_xarm_base_from_color is not None:
        values["camera_T_xarm_base_from_color"] = camera.T_xarm_base_from_color.reshape(-1).tolist()
    return values


def robot_recording_parameters(runtime: RealConfig, *, action_mode: str) -> dict[str, dict[str, object]]:
    """记录当前动作模式使用的机器人参数。"""
    parameters = {
        "arm": {name: getattr(runtime.arm, name) for name in (
            "ip", "collision_sensitivity", "tcp_load_mass_kg", "tcp_load_cog_mm",
            "joint_limit_lower", "joint_limit_upper", "max_joint_velocity_deg_per_s",
            "max_joint_acceleration_deg_per_s2", "max_joint_jerk_deg_per_s3", "servo_hz",
            "feedback_hz", "feedback_max_age_s", "standstill_position_tolerance_rad",
            "standstill_velocity_tolerance_rad_s",
        )},
        "hand": {name: getattr(runtime.hand, name) for name in (
            "enabled", "comm_type", "device_name", "device_id", "qpos_min_rad", "qpos_max_rad",
            "kp", "ki", "kd", "tor_max", "feedback_max_age_s", "crc_retries", "crc_retry_interval_s",
            "tactile_max_age_s", "tactile_calibration_samples", "tactile_calibration_timeout_s",
            "tactile_contact_limits", "tactile_residual_limits",
        )},
    }
    if runtime.hand.comm_type == "serial":
        parameters["hand"]["baudrate"] = runtime.hand.baudrate
    if action_mode == "eef":
        parameters["motion"] = asdict(runtime.motion)
        parameters["environment"] = {
            "workspace": asdict(runtime.environment.workspace),
            "eef_workspace_tolerance_m": runtime.environment.eef_workspace_tolerance_m,
        }
    return parameters


def decode_camera_extrinsic(meta):
    return validate_rigid_transform(
        np.asarray(meta["camera_T_xarm_base_from_color"]).reshape(4, 4),
        label="camera_T_xarm_base_from_color",
    )
