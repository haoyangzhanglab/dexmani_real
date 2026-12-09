"""VR 输入的形态标定和相邻腕包检查，供遥操作和人工干预共用。"""

import logging
import time
from collections.abc import Callable
from math import acos, degrees

import numpy as np

from dexmani_real.geometry.hand import (
    HandGeometryRejected,
    hand_lengths,
    prepare_landmarks,
)
from dexmani_real.robot.commands import OperationCancelled
from dexmani_real.utils.timing import sample_is_fresh

logger = logging.getLogger(__name__)

VR_RECOVERY_SAMPLES = 3


class StartPoseRejected(ValueError):
    """实测起点无法建立 VR 映射。"""


class VRPoseRepeatMonitor:
    """只在新组合观测上计时，同一静止区间告警一次。"""

    def __init__(self, threshold_s: float, timing=None):
        self.threshold_ns = threshold_s * 1e9
        self.timing = timing
        self.since_ns: int | None = None

    def reset(self, control_ns: int | None = None) -> None:
        self.since_ns = control_ns

    def observe(self, same_hand: bool, control_ns: int, sequence: int) -> None:
        if not same_hand:
            self.reset(control_ns)
        elif self.since_ns is not None:
            duration_ns = control_ns - self.since_ns
            if duration_ns >= self.threshold_ns:
                self.since_ns = None
                logger.warning(
                    "VR 新观测的腕姿与 21 个关键点已 %.2f s 完全相同，疑似追踪冻结，序号 %d",
                    duration_ns / 1e9, sequence,
                )
                if self.timing is not None:
                    self.timing.add(
                        "vr_pose_repeated", timestamp_ns=control_ns, vr_sequence_id=sequence,
                        duration_ns=duration_ns,
                    )


def _wrist_pose_jumped(
    previous, vr, control_ns, *, wrist_control_ns, control_dt_ns, config, timing=None
) -> bool:
    control_interval_ns = control_ns - wrist_control_ns
    wrist_interval_ns = int(vr["wrist_recv_ts_ns"]) - int(previous["wrist_recv_ts_ns"])
    # TCP 可成批到包，两次新腕包的控制间隔和接收间隔共用同一单步上限。
    budget_s = min(max(control_interval_ns, wrist_interval_ns), 1.5 * control_dt_ns) / 1e9
    displacement_m = float(np.linalg.norm(vr["wrist_pos"] - previous["wrist_pos"]))
    dot = abs(float(np.dot(vr["wrist_quat_wxyz"], previous["wrist_quat_wxyz"])))
    rotation_deg = degrees(2.0 * acos(min(dot, 1.0)))
    if (
        displacement_m <= config.vr_max_wrist_speed_m_s * budget_s
        and rotation_deg <= config.vr_max_wrist_angular_speed_deg_s * budget_s
    ):
        return False
    logger.warning(
        "VR 腕姿突变，暂停跟随，序号 %d，位移 %.1f mm，转角 %.1f°，"
        "新腕包控制间隔 %.1f ms，接收间隔 %.1f ms（限值使用 %.1f ms）",
        vr["sequence_id"],
        displacement_m * 1e3,
        rotation_deg,
        control_interval_ns / 1e6,
        wrist_interval_ns / 1e6,
        budget_s * 1e3,
    )
    if timing is not None:
        timing.add(
            "vr_pose_jump",
            timestamp_ns=control_ns,
            vr_sequence_id=vr["sequence_id"],
            displacement_m=displacement_m,
            rotation_deg=rotation_deg,
            budget_s=budget_s,
            control_interval_ns=control_interval_ns,
            wrist_recv_interval_ns=wrist_interval_ns,
        )
    return True


def vr_motion(
    previous, vr, control_ns, *, hand_enabled, wrist_control_ns, control_dt_ns, config, timing=None
):
    new_wrist = vr["wrist_sequence_id"] != previous["wrist_sequence_id"]
    quaternion = vr["wrist_quat_wxyz"]
    previous_quaternion = previous["wrist_quat_wxyz"]
    same_wrist = np.array_equal(vr["wrist_pos"], previous["wrist_pos"]) and (
        np.array_equal(quaternion, previous_quaternion) or np.array_equal(quaternion, -previous_quaternion)
    )
    jumped = (
        new_wrist
        and not same_wrist
        and _wrist_pose_jumped(
            previous,
            vr,
            control_ns,
            wrist_control_ns=wrist_control_ns,
            control_dt_ns=control_dt_ns,
            config=config,
            timing=timing,
        )
    )
    same_hand = same_wrist and (not hand_enabled or np.array_equal(vr["landmarks"], previous["landmarks"]))
    return new_wrist, same_hand, jumped


def calibrate_hand(retargeter, channels, stale_threshold_s: float, may_continue: Callable[[], bool]) -> None:
    """只统计新鲜的独立关键点包。"""
    if retargeter is None:
        return
    config = retargeter.config
    print("正在标定手部骨长：请保持右手清晰可见；无需保持伸直。S 或 Esc 可取消。", flush=True)
    deadline_ns = time.monotonic_ns() + int(config.calibration_timeout_s * 1e9)
    measurements: list[np.ndarray] = []
    connection_epoch = channels.vr_connection_epoch.value
    last_sequence = 0
    last_error = "no fresh hand frames"
    while True:
        if not may_continue():
            raise OperationCancelled("hand calibration cancelled")
        current_epoch = channels.vr_connection_epoch.value
        if current_epoch != connection_epoch:
            connection_epoch = current_epoch
            measurements.clear()
            last_sequence = 0
            last_error = "VR transport disconnected"
        if len(measurements) >= config.calibration_samples:
            break
        result = channels.vr_ring.read()
        if result is not None:
            frame, _ = result
            sequence = int(frame["landmarks_sequence_id"])
            stamp = int(frame["landmarks_recv_ts_ns"])
            now_ns = time.monotonic_ns()
            if (
                int(frame["connection_epoch"]) == connection_epoch
                and sequence > last_sequence
                and stamp < deadline_ns
                and sample_is_fresh(stamp, stale_threshold_s, now_ns)
            ):
                last_sequence = sequence
                try:
                    measurement = hand_lengths(prepare_landmarks(frame["landmarks"]))
                except HandGeometryRejected as exc:
                    last_error = str(exc)
                else:
                    measurements.append(measurement)
                    if len(measurements) == config.calibration_samples:
                        continue  # 不再等待采样，先复核取消状态和连接 epoch。
        if time.monotonic_ns() >= deadline_ns:
            raise RuntimeError(
                f"hand calibration timed out ({len(measurements)}/{config.calibration_samples}): {last_error}"
            )
        time.sleep(0.005)
    retargeter.calibrate(measurements)
    logger.info("Hand morphology calibrated from %s distinct landmark packets", len(measurements))
