"""示教恢复和 DAgger 交接共用的实测停稳与 VR 锚定。"""

import logging
import time
from math import cos, radians

import numpy as np

from dexmani_real.devices.arm.standstill import ArmStandstillTracker
from dexmani_real.devices.hand.standstill import HAND_STANDSTILL_DWELL_NS, HandStandstillTracker
from dexmani_real.devices.state import RobotState
from dexmani_real.geometry.robot_model import (
    FEEDBACK_POSITION_ROUNDOFF_RAD,
    XHAND_RATED_LIMITS,
    XHAND_SDK_JOINT_NAMES,
    HandTargetRejected,
    hand_reference_from_feedback,
)
from dexmani_real.teleop.retargeting.landmarks import HandShape
from dexmani_real.teleop.tracker import VRUpdate, wrist_delta
from dexmani_real.teleop.wrist import StartPoseRejected

logger = logging.getLogger(__name__)

WRIST_STABILITY_M = 0.005
WRIST_STABILITY_DEG = 3.0
TIP_STABILITY_M = 0.002
HAND_STABILITY_RAD = radians(5)
MIN_STABLE_NS = 100_000_000
ARM_STABLE_SAMPLES = 3
HAND_STABLE_INTERVALS = 3


def anchor_parameters() -> dict:
    return {
        "max_tip_displacement_m": TIP_STABILITY_M,
        "max_posture_change_rad": HAND_STABILITY_RAD,
        "max_direction_change_rad": HAND_STABILITY_RAD,
        "max_wrist_displacement_m": WRIST_STABILITY_M,
        "max_wrist_rotation_deg": WRIST_STABILITY_DEG,
        "stable_intervals": HAND_STABLE_INTERVALS,
        "min_duration_s": MIN_STABLE_NS * 1e-9,
    }


class VRAnchorWindow:
    """按完整帧计数。所有可用分量都与窗口首帧比较，避免把慢速移手算作稳定。"""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.first: dict | None = None
        self.first_shape: HandShape | None = None
        self.samples = 0

    def update(self, vr: dict, shape: HandShape | None, *, fresh: bool = True) -> bool:
        if self.first is not None:
            distance, angle = wrist_delta(self.first, vr)
            if distance > WRIST_STABILITY_M or angle > WRIST_STABILITY_DEG:
                self.reset()
            elif shape is not None and self.first_shape is not None:
                tips = np.linalg.norm(shape.vectors - self.first_shape.vectors, axis=1)
                angles = np.abs(shape.posture - self.first_shape.posture)
                cosines = (shape.directions * self.first_shape.directions).sum(axis=1)
                if (
                    tips.max() > TIP_STABILITY_M
                    or angles.max() > HAND_STABILITY_RAD
                    or cosines.min() < cos(HAND_STABILITY_RAD)
                ):
                    self.reset()
        # 等待配对时仍能看到单路移手，但不能把它算作新的稳定样本。
        if not fresh:
            return False
        if self.first is None:
            self.first, self.first_shape = vr, shape
        self.samples += 1
        required = ARM_STABLE_SAMPLES if shape is None else HAND_STABLE_INTERVALS + 1
        if self.samples < required:
            return False
        duration = vr["wrist_recv_ts_ns"] - self.first["wrist_recv_ts_ns"]
        if shape is not None:
            duration = min(duration, vr["landmarks_recv_ts_ns"] - self.first["landmarks_recv_ts_ns"])
        return duration >= MIN_STABLE_NS


class VRRecovery:
    """新保持回执开始一次停稳检查。反馈按设备时间累计，VR 只在控制拍采样。"""

    def __init__(self, robot, teleoperator):
        self.robot = robot
        self.teleoperator = teleoperator
        self.arm = ArmStandstillTracker(robot.arm_config)
        self.hand = HandStandstillTracker(robot.hand_config) if teleoperator.hand_retargeter is not None else None
        self.window = VRAnchorWindow()
        self.requested_ns: int | None = None
        self.reset(None)

    @property
    def after_ns(self) -> int | None:
        if self.requested_ns is None or self.confirmed_ns is None:
            return None
        return max(self.requested_ns, self.confirmed_ns)

    def reset(self, confirmed_ns: int | None) -> None:
        """新保持清空映射和停稳历史，保留操作员的恢复请求。"""
        self.teleoperator.clear()
        self.confirmed_ns = confirmed_ns
        self.hand_wait_until_ns: int | None = None
        self.arm.reset()
        if self.hand is not None:
            self.hand.reset()
        self.window.reset()

    def observe(self, row: RobotState | None = None, *, deadline_ns: int | None = None) -> RobotState | None:
        """拍间或求解后读取新反馈。控制拍可复用已核对时效的快照。"""
        if row is None:
            row = self.robot.read_state(deadline_ns=deadline_ns)
            row.require_feedback(self.robot.arm_config, self.robot.hand_config)
        after = self.confirmed_ns
        if after is None or self.robot.hand_feedback_after_ns > after:
            return None
        now = time.monotonic_ns()
        stamp = int(row.arm["timestamp_ns"][0])
        if stamp < after:
            return None
        settled = self.arm.observe(row.arm, observed_ns=now)
        first = self.window.first
        if first is not None and not self.arm.stable_since(first["wrist_recv_ts_ns"]):
            self.window.reset()
            return None
        if self.hand is None:
            # 纯臂模式沿用三个新腕包的恢复窗口，实测也要推进且整个窗口内停稳。
            return row if self.arm.stable_since(stamp) else None
        assert row.hand is not None
        hand_settled = self.hand.observe(
            row.hand[0], after_ns=max(after, self.robot.hand.strict_after_ns), observed_ns=now
        )
        return row if settled and hand_settled else None

    def ready(self, row, motion: VRUpdate, shape: HandShape | None) -> bool:
        """只有新的完整样本才能累计停稳时间。手形零点取最后一帧。"""
        if motion not in ("fresh", "pending") or self.robot.arm_hold_pending:
            self.window.reset()
            return False
        settled = self.observe(row) is not None
        vr = row.vr
        if not row.sampled_since(self.after_ns, hand_enabled=self.hand is not None) or not self.arm.stable_since(
            vr["wrist_recv_ts_ns"]
        ):
            self.window.reset()
            return False
        if not self.window.update(vr, shape, fresh=motion == "fresh") or not settled:
            return False
        assert self.window.first is not None
        start = self.window.first["wrist_recv_ts_ns"]
        if int(row.arm["timestamp_ns"][0]) <= start:
            return False
        return self._hand_start_ready(row)

    def recheck(self, *, deadline_ns: int) -> RobotState | None:
        """停稳容差内的漂移仍可能跨过操作限位，或让原本分离的手指相交。"""
        state = self.observe(deadline_ns=deadline_ns)
        if state is None or not self._hand_start_ready(state):
            self.teleoperator.clear()
            self.window.reset()
            return None
        if self.hand is not None:
            assert state.hand is not None
            if self.teleoperator.hand_retargeter.fingers.intersects(state.hand["qpos"][0]):
                raise StartPoseRejected("重新锚定期间实测手指网格相交，请核对抓握姿态")
        return state

    def _hand_start_ready(self, row: RobotState) -> bool:
        """已停稳且无告警。实测超出操作范围时只等新反馈，不将裁剪值作为抓握锚点。"""
        if self.hand is None:
            return True
        assert row.hand is not None
        q = row.hand["qpos"][0]
        deviation = np.maximum(self.robot.hand_lower - q, q - self.robot.hand_upper)
        if deviation.max() <= FEEDBACK_POSITION_ROUNDOFF_RAD:
            self.hand_wait_until_ns = None
            return True
        try:
            hand_reference_from_feedback(q, *XHAND_RATED_LIMITS)
        except HandTargetRejected as exc:
            raise StartPoseRejected(str(exc)) from exc
        joint = int(np.argmax(deviation))
        detail = f"{XHAND_SDK_JOINT_NAMES[joint]} 超出操作范围 {np.rad2deg(deviation[joint]):.3f}°"
        now = time.monotonic_ns()
        if self.hand_wait_until_ns is None:
            self.hand_wait_until_ns = now + HAND_STANDSTILL_DWELL_NS
            logger.warning("%s，保持并等待手部实测恢复。", detail)
        elif now >= self.hand_wait_until_ns:
            raise StartPoseRejected(f"手部锚定起点持续越界，{detail}")
        return False
