"""示教恢复和 DAgger 交接共用的实测停稳与 VR 锚定。"""

import logging
import time
from math import cos
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.configs.control.teleop import AnchorConfig
from dexmani_real.kinematics import robot_model
from dexmani_real.retargeting.landmarks import HandShape
from dexmani_real.retargeting.wrist import StartPoseRejected, wrist_delta
from dexmani_real.robots.state import RobotState
from dexmani_real.robots.xarm7.standstill import ArmStandstillTracker
from dexmani_real.robots.xhand.standstill import HAND_STANDSTILL_DWELL_NS, HandStandstillTracker
from dexmani_real.utils.timing import sample_is_fresh

if TYPE_CHECKING:
    from dexmani_real.teleoperators.vr.tracking import VRUpdate

logger = logging.getLogger(__name__)


class VRAnchorWindow:
    """按完整帧计数。所有可用分量都与窗口首帧比较，避免把慢速移手算作稳定。"""

    def __init__(self, config: AnchorConfig):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.first: dict | None = None
        self.first_shape: HandShape | None = None
        self.samples = 0

    def update(self, vr: dict, shape: HandShape | None, *, fresh: bool) -> bool:
        config = self.config
        if self.first is not None:
            distance, angle = wrist_delta(self.first, vr)
            if distance > config.wrist_stability_m or angle > config.wrist_stability_deg:
                self.reset()
            elif shape is not None and self.first_shape is not None:
                tips = np.linalg.norm(shape.vectors - self.first_shape.vectors, axis=1)
                angles = np.abs(shape.posture - self.first_shape.posture)
                cosines = (shape.directions * self.first_shape.directions).sum(axis=1)
                if (
                    tips.max() > config.tip_stability_m
                    or angles.max() > config.hand_stability_rad
                    or cosines.min() < cos(config.hand_stability_rad)
                ):
                    self.reset()
        # 等待配对时仍能看到单路移手，但不能把它算作新的稳定样本。
        if not fresh:
            return False
        if self.first is None:
            self.first, self.first_shape = vr, shape
        self.samples += 1
        required = config.arm_samples if shape is None else config.hand_intervals + 1
        if self.samples < required:
            return False
        duration = vr["wrist_recv_ts_ns"] - self.first["wrist_recv_ts_ns"]
        if shape is not None:
            duration = min(duration, vr["landmarks_recv_ts_ns"] - self.first["landmarks_recv_ts_ns"])
        return duration >= round(config.min_duration_s * 1e9)


class VRRecovery:
    """新保持回执开始一次停稳检查。反馈按设备时间累计，VR 只在控制拍采样。"""

    def __init__(self, robot, teleoperator):
        self.robot = robot
        self.teleoperator = teleoperator
        self.arm = ArmStandstillTracker(robot.arm_config)
        self.hand = HandStandstillTracker(robot.hand_config) if teleoperator.hand_retargeter is not None else None
        self.window = VRAnchorWindow(teleoperator.config.anchor)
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
        self.hand_outside_ns: int | None = None
        self.hand_sample_ns = 0
        self.hand_issue: ValueError | None = None
        self.arm.reset()
        if self.hand is not None:
            self.hand.reset()
        self.window.reset()

    def observe(self, row: RobotState | None = None) -> RobotState | None:
        """拍间或求解后读取新反馈。控制拍可复用已核对时效的快照。"""
        if row is None:
            row = self.robot.read_state()
            row.require_feedback(self.robot.arm_config, self.robot.hand_config)
        after = self.confirmed_ns
        if after is None or (self.robot.hand is not None and self.robot.hand.feedback_after_ns > after):
            self.hand_outside_ns = None
            return None
        now = time.monotonic_ns()
        if self.hand is not None:
            assert row.hand is not None
            self._observe_hand(row.hand[0], after, now)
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

    def ready(self, row, motion: "VRUpdate", shape: HandShape | None) -> bool:
        """只有新的完整样本才能累计停稳时间。手形零点取最后一帧。"""
        if motion not in ("fresh", "pending") or self.robot.arm_hold_pending:
            self.window.reset()
            # 缺包或制动期间只更新手部越界证据，不提前累计建锚所需的停稳窗口。
            if self.hand is not None and self.confirmed_ns is not None:
                self._observe_hand(row.hand[0], self.confirmed_ns, time.monotonic_ns())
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

    def recheck(self) -> RobotState | None:
        """停稳容差内的漂移仍可能跨过操作限位。"""
        state = self.observe()
        if state is None or not self._hand_start_ready(state):
            self.teleoperator.clear()
            self.window.reset()
            return None
        return state

    def _observe_hand(self, sample, after_ns: int, now: int) -> None:
        """按手部查询时间累计越界，腕姿和求解时机不影响计时。"""
        after_ns = max(after_ns, self.robot.hand.strict_after_ns)
        stamp = int(sample["timestamp_ns"])
        age = self.robot.hand_config.feedback_max_age_s
        if stamp <= after_ns or not sample_is_fresh(stamp, age, now):
            self.hand_sample_ns = 0
            self.hand_outside_ns = None
            return
        if stamp == self.hand_sample_ns:
            return
        if self.hand_sample_ns <= after_ns or not sample_is_fresh(self.hand_sample_ns, age, stamp):
            self.hand_outside_ns = None
        self.hand_sample_ns = stamp
        try:
            robot_model.hand_target_from_feedback(
                sample["qpos"],
                self.robot.hand_lower,
                self.robot.hand_upper,
                max_step_rad=robot_model.FEEDBACK_POSITION_ROUNDOFF_RAD,
            )
        except ValueError as exc:
            self.hand_issue = exc.with_traceback(None)
            if self.hand_outside_ns is None:
                self.hand_outside_ns = stamp
        else:
            self.hand_issue = self.hand_outside_ns = None

    def _hand_start_ready(self, row: RobotState) -> bool:
        if self.hand is None:
            return True
        assert row.hand is not None
        if self.hand_sample_ns != int(row.hand["timestamp_ns"][0]):
            return False
        if self.hand_issue is None:
            return True
        if not isinstance(self.hand_issue, robot_model.HandTargetRejected):
            raise StartPoseRejected(str(self.hand_issue)) from self.hand_issue
        if self.hand_outside_ns is not None and self.hand_sample_ns - self.hand_outside_ns >= HAND_STANDSTILL_DWELL_NS:
            raise StartPoseRejected(f"手部锚定起点持续越界，{self.hand_issue}")
        return False
