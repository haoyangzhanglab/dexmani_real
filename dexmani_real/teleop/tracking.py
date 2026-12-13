"""VR 输入的形态标定和相邻腕包检查，供遥操作和人工干预共用。"""

import logging
import time
from collections.abc import Callable
from math import acos, degrees

import numpy as np

from dexmani_real.geometry.hand import HandGeometryRejected, PalmLandmarks
from dexmani_real.robot.commands import OperationCancelled
from dexmani_real.utils.timing import sample_is_fresh

logger = logging.getLogger(__name__)

VR_RECOVERY_SAMPLES = 3


class StartPoseRejected(ValueError):
    """实测起点无法建立 VR 映射。"""


class VRMotionTracker:
    """仅比较连续的 VR 观测。腕包和关键点独立更新，腕部限速沿用上次新腕包的控制时刻。"""

    def __init__(self, config, *, hand_enabled: bool, timing=None):
        self.config, self.hand_enabled, self.timing = config, hand_enabled, timing
        self.reset()

    def reset(self):
        self.previous: dict | None = None
        self.repeat_since_ns: int | None = None

    def update(self, row, control_dt_ns: int) -> tuple[bool, bool, bool] | None:
        """首帧和重复帧不产生运动。新帧返回腕包是否更新、整帧姿态是否相同、腕姿是否跳变。"""
        previous = self.previous
        vr = row.vr
        control_ns = row.control_timestamp_ns
        if previous is None:
            self.previous = vr
            self.wrist_control_ns = self.repeat_since_ns = control_ns
            return None
        # 两个来源都没推进时不续租。保留上次基准，下一拍仍需检查腕姿跳变。
        if vr["wrist_recv_ts_ns"] <= previous["wrist_recv_ts_ns"] and (
            not self.hand_enabled or vr["landmarks_recv_ts_ns"] <= previous["landmarks_recv_ts_ns"]
        ):
            return None

        self.previous = vr
        new_wrist = vr["wrist_sequence_id"] != previous["wrist_sequence_id"]
        q, prev_q = vr["wrist_quat_wxyz"], previous["wrist_quat_wxyz"]
        same_wrist = np.array_equal(vr["wrist_pos"], previous["wrist_pos"]) and (
            np.array_equal(q, prev_q) or np.array_equal(q, -prev_q)
        )
        jumped = new_wrist and not same_wrist and self._wrist_pose_jumped(previous, row, control_dt_ns)
        if new_wrist:
            self.wrist_control_ns = control_ns
        pose_repeated = same_wrist and (not self.hand_enabled or np.array_equal(vr["landmarks"], previous["landmarks"]))
        return new_wrist, pose_repeated, jumped

    def check_repeat(self, row, pose_repeated: bool) -> None:
        """新观测持续静止时只告警一次，姿态变化后重新计时。"""
        control_ns = row.control_timestamp_ns
        if not pose_repeated:
            self.repeat_since_ns = control_ns
            return
        if self.repeat_since_ns is None:
            return
        duration_ns = control_ns - self.repeat_since_ns
        if duration_ns < self.config.vr_stale_threshold_s * 1e9:
            return
        self.repeat_since_ns = None
        sequence = row.vr["sequence_id"]
        logger.warning("VR 新观测的腕姿与 21 个关键点已 %.2f s 完全相同，疑似追踪冻结，序号 %d", duration_ns / 1e9, sequence)
        if self.timing is not None:
            self.timing.add("vr_pose_repeated", timestamp_ns=control_ns, vr_sequence_id=sequence, duration_ns=duration_ns)

    def _wrist_pose_jumped(self, previous, row, control_dt_ns: int) -> bool:
        vr = row.vr
        control_interval_ns = row.control_timestamp_ns - self.wrist_control_ns
        wrist_interval_ns = int(vr["wrist_recv_ts_ns"]) - int(previous["wrist_recv_ts_ns"])
        # TCP 可成批到包，两次新腕包的控制间隔和接收间隔共用同一单步上限。
        budget_s = min(max(control_interval_ns, wrist_interval_ns), 1.5 * control_dt_ns) / 1e9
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
