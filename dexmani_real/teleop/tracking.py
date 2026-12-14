"""VR 输入的形态标定和相邻腕包检查，供遥操作和人工干预共用。"""

import logging
import time
from collections.abc import Callable
from math import acos, degrees
from typing import NamedTuple

import numpy as np

from dexmani_real.geometry.hand import HandGeometryRejected, PalmLandmarks
from dexmani_real.utils.timing import sample_is_fresh

logger = logging.getLogger(__name__)

VR_RECOVERY_SAMPLES = 3


class StartPoseRejected(ValueError):
    """实测起点无法建立 VR 映射。"""


class VRUpdate(NamedTuple):
    new_wrist: bool
    new_landmarks: bool
    pose_repeated: bool
    jumped: bool


class VRMotionTracker:
    """仅比较连续的 VR 观测。腕包和关键点独立更新，腕部限速沿用上次新腕包的控制时刻。"""

    def __init__(self, config, *, control_dt_ns: int, hand_enabled: bool, timing=None):
        self.control_dt_ns = control_dt_ns
        self.config, self.hand_enabled, self.timing = config, hand_enabled, timing
        self.reset()

    def reset(self):
        self._previous: dict | None = None
        self._repeat_since_ns: int | None = None

    def update(self, row, *, active: bool) -> VRUpdate | None:
        """首帧只建基准，同一来源不续租。持续静止只在正常跟踪期间计时。"""
        previous = self._previous
        vr = row.vr
        control_ns = row.control_timestamp_ns
        if previous is None:
            self._previous = vr
            self.wrist_control_ns = self._repeat_since_ns = control_ns
            return None
        # 两个来源都没推进时不续租。保留上次基准，下一拍仍需检查腕姿跳变。
        if vr["wrist_recv_ts_ns"] <= previous["wrist_recv_ts_ns"] and (
            not self.hand_enabled or vr["landmarks_recv_ts_ns"] <= previous["landmarks_recv_ts_ns"]
        ):
            return None

        self._previous = vr
        new_wrist = vr["wrist_sequence_id"] != previous["wrist_sequence_id"]
        new_landmarks = self.hand_enabled and vr["landmarks_sequence_id"] != previous["landmarks_sequence_id"]
        q, prev_q = vr["wrist_quat_wxyz"], previous["wrist_quat_wxyz"]
        same_wrist = np.array_equal(vr["wrist_pos"], previous["wrist_pos"]) and (
            np.array_equal(q, prev_q) or np.array_equal(q, -prev_q)
        )
        jumped = new_wrist and not same_wrist and self._wrist_pose_jumped(previous, row)
        if new_wrist:
            self.wrist_control_ns = control_ns
        pose_repeated = same_wrist and (not self.hand_enabled or np.array_equal(vr["landmarks"], previous["landmarks"]))
        if active and self.hand_enabled and pose_repeated:
            self._warn_if_frozen(row)
        else:
            self._repeat_since_ns = control_ns
        return VRUpdate(new_wrist, new_landmarks, pose_repeated, jumped)

    def _warn_if_frozen(self, row) -> None:
        control_ns = row.control_timestamp_ns
        if self._repeat_since_ns is None:
            return
        duration_ns = control_ns - self._repeat_since_ns
        if duration_ns < self.config.vr_stale_threshold_s * 1e9:
            return
        self._repeat_since_ns = None
        sequence = row.vr["sequence_id"]
        logger.warning("VR 新观测的腕姿与 21 个关键点已 %.2f s 完全相同，疑似追踪冻结，序号 %d", duration_ns / 1e9, sequence)
        if self.timing is not None:
            self.timing.add("vr_pose_repeated", timestamp_ns=control_ns, vr_sequence_id=sequence, duration_ns=duration_ns)

    def _wrist_pose_jumped(self, previous, row) -> bool:
        vr = row.vr
        control_interval_ns = row.control_timestamp_ns - self.wrist_control_ns
        wrist_interval_ns = int(vr["wrist_recv_ts_ns"]) - int(previous["wrist_recv_ts_ns"])
        # TCP 可成批到包，两次新腕包的控制间隔和接收间隔共用同一单步上限。
        budget_s = min(max(control_interval_ns, wrist_interval_ns), 1.5 * self.control_dt_ns) / 1e9
        displacement_m = float(np.linalg.norm(vr["wrist_pos"] - previous["wrist_pos"]))
        dot = abs(float(np.dot(vr["wrist_quat_wxyz"], previous["wrist_quat_wxyz"])))
        rotation_deg = degrees(2.0 * acos(min(dot, 1.0)))
        if (
            displacement_m <= self.config.vr_max_wrist_speed_m_s * budget_s
            and rotation_deg <= self.config.vr_max_wrist_angular_speed_deg_s * budget_s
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
        if self.timing is not None:
            self.timing.add(
                "vr_pose_jump",
                timestamp_ns=row.control_timestamp_ns,
                vr_sequence_id=vr["sequence_id"],
                displacement_m=displacement_m,
                rotation_deg=rotation_deg,
                budget_s=budget_s,
                control_interval_ns=control_interval_ns,
                wrist_recv_interval_ns=wrist_interval_ns,
            )
        return True


def calibrate_hand(retargeter, channels, stale_threshold_s: float, check_startup: Callable[[], None]) -> None:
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
        check_startup()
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
                    palm = PalmLandmarks(frame["landmarks"])
                except HandGeometryRejected as exc:
                    last_error = str(exc)
                else:
                    measurements.append(np.r_[palm.lengths[:, 1:].ravel(), palm.palm_width])
                    if len(measurements) == config.calibration_samples:
                        continue  # 不再等待采样，先复核取消状态和连接 epoch。
        if time.monotonic_ns() >= deadline_ns:
            raise RuntimeError(
                f"hand calibration timed out ({len(measurements)}/{config.calibration_samples}): {last_error}"
            )
        time.sleep(0.005)
    retargeter.calibrate(measurements)
    logger.info("Hand morphology calibrated from %s distinct landmark packets", len(measurements))
