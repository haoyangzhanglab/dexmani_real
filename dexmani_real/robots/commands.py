from __future__ import annotations

import time
from dataclasses import KW_ONLY, asdict, dataclass

import numpy as np

from dexmani_real.configs.real import XArm7Config, XHandConfig
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF, XARM7_JOINT_NAMES, XHAND_SDK_JOINT_NAMES
from dexmani_real.robots.xhand.feedback import OVERCURRENT_WARNING_CODE
from dexmani_real.utils import error_detail, fields, require, sample_is_fresh

# 设备 owner 检查目标租期；它不代表物理停止延迟。
COMMAND_LEASE_NS = 2_000_000_000
ARM_RECEIPT_FIELDS = fields("arm_taken_ns servo_started_ns servo_returned_ns", "i8") + [("servo_ok", "?")]


@dataclass(slots=True)
class CommandStream:
    """一次流式控制的周期和最近完整提交。XArm7XHand 独占更新，调度和恢复流程只读。"""

    period_ns: int = 0
    last: CommandSubmission | None = None

    @property
    def last_joint_submission(self) -> CommandSubmission | None:
        """只有紧邻的完整臂手提交可作为连续限速起点。"""
        last = self.last
        return last if last is not None and last.command.hand_qpos is not None else None

    @property
    def expires_ns(self) -> int | None:
        return self.last.arm_expires_ns if self.last is not None else None

    def limit(self, deadline_ns: int) -> int:
        """新请求必须在旧目标到期前完成，不能用新目标的有效期延长提交时间。"""
        return deadline_ns if self.expires_ns is None else min(self.expires_ns, deadline_ns)

    def expired(self, now_ns: int) -> bool:
        return self.expires_ns is not None and now_ns >= self.expires_ns


@dataclass(frozen=True, slots=True)
class RobotCommand:
    arm_qpos: np.ndarray | None = None
    hand_qpos: np.ndarray | None = None
    arm_hold: bool = False  # 从当前伺服参考减速到零并保持，不退出 Mode 1。

    def __post_init__(self):
        if self.arm_hold:
            require(self.arm_qpos is None and self.hand_qpos is None, "arm hold cannot carry a position target")
            return
        require(self.arm_qpos is not None, "streaming requires an arm target or an explicit arm hold")
        for name in ("arm_qpos", "hand_qpos"):
            value = getattr(self, name)
            if value is not None:
                value = np.array(value, dtype=np.float64, copy=True)
                value.flags.writeable = False
                object.__setattr__(self, name, value)

    def joint_delta(self, arm, hand) -> np.ndarray:
        assert self.arm_qpos is not None and self.hand_qpos is not None
        return np.concatenate((self.arm_qpos - arm, self.hand_qpos - hand))


ARM_HOLD = RobotCommand(arm_hold=True)


def target_speeds(arm, hand) -> np.ndarray:
    return np.repeat([arm.max_joint_velocity_rad_per_s, hand.max_joint_speed_rad_s], [ARM_DOF, HAND_DOF])


def check_target_steps(delta, speeds, *, dt_s, first_row=None):
    limits, steps = speeds * dt_s, np.abs(delta)
    # 只为关节角减法和时钟换算留浮点余量。
    outside = ~np.isfinite(steps) | (steps > limits + 1e-9)
    if outside.any():
        index = outside.argmax()
        row, joint = divmod(index, len(speeds))
        name = (*XARM7_JOINT_NAMES, *XHAND_SDK_JOINT_NAMES)[joint]
        location = "" if first_row is None else f" at row {first_row + row}"
        raise ValueError(f"{name}{location}: step {steps.flat[index]:.6g} rad exceeds {limits[joint]:.6g}")
    return steps


@dataclass(frozen=True, slots=True, kw_only=True)
class HandWrite:
    """每次实际进入 SDK 的写入一条记录。回执尚未发布时返回码未知。"""

    started_ns: int
    reply_ns: int | None
    return_code: int | None


@dataclass
class Submission:
    attempt_ns: int
    submit_by_ns: int
    _: KW_ONLY
    hand_feedback_timestamp_ns: int | None = None
    hand_write: HandWrite | None = None
    hand_request_id: int = 0
    hand_confirmed_ns: int | None = None


@dataclass
class HandHold(Submission):
    """独立保持的目标由设备进程根据实测位置限幅。"""

    hand_target: np.ndarray | None = None
    stage: str = "hand_feedback"


@dataclass
class CommandSubmission(Submission):
    command: RobotCommand
    arm_expires_ns: int
    command_id: int = 0
    stage: str = "validation"
    arm_published_ns: int | None = None
    feedback_overcurrent: bool = False
    arm_feedback: np.void | None = None
    previous_command_id: int = 0
    previous_arm_target: np.ndarray | None = None

    def observe_hand(self, frame: np.ndarray | None) -> None:
        """复查可补充过流证据，不能延长首次反馈的有效期。"""
        if frame is None:
            raise FeedbackUnavailable("missing hand feedback for position command")
        if self.hand_feedback_timestamp_ns is None:
            self.hand_feedback_timestamp_ns = int(frame["timestamp_ns"][0])
        self.feedback_overcurrent |= bool(frame["overcurrent"][0])

    @property
    def overcurrent(self) -> bool:
        """RPC 确认丢失时仍保留已收到的 SDK 告警。"""
        return self.feedback_overcurrent or (
            self.hand_write is not None and self.hand_write.return_code == OVERCURRENT_WARNING_CODE
        )

    def failure_event(self, error: BaseException) -> dict:
        """邮箱发布只证明臂目标可见。手部 SDK 进入、回包和本进程确认分别记录。"""
        uncertain = isinstance(error, HandCommandUnconfirmed) or not isinstance(error, Exception)
        published = self.arm_published_ns is not None
        arm: str | None = "published_to_mailbox" if published else "not_submitted"
        if not published and self.stage == "arm_publication" and not isinstance(error, Exception):
            arm = None
        hand: str | None
        if self.command.hand_qpos is None:
            hand = "not_requested"
        elif self.hand_confirmed_ns is not None:
            hand = "sdk_reply_received"
        elif self.hand_write:
            hand = "write_attempted_unconfirmed"
        elif self.stage == "hand_submission" and uncertain:
            hand = None
        else:
            hand = "rejected_before_write" if self.stage.startswith("hand_") else "not_attempted"
        if arm is None or hand in (None, "write_attempted_unconfirmed"):
            outcome = "submission_unknown"
        elif published and hand in ("sdk_reply_received", "not_requested"):
            outcome = "rejected_after_submission"
        elif published or self.hand_confirmed_ns is not None:
            outcome = "partial_submission"
        else:
            outcome = "rejected_before_any_submission"

        def target(q):
            return [float(v) if np.isfinite(v) else None for v in q.flat] if q is not None else None

        return dict(
            error_detail(self.stage, error),
            command_id=self.command_id,
            outcome=outcome,
            attempt_ns=self.attempt_ns,
            submit_by_ns=self.submit_by_ns,
            arm_published_ns=self.arm_published_ns,
            arm_status=arm,
            arm_hold=self.command.arm_hold,
            arm_target_rad=target(self.command.arm_qpos),
            hand_status=hand,
            hand_request_id=self.hand_request_id,
            hand_target_rad=target(self.command.hand_qpos),
            hand_write=asdict(self.hand_write) if self.hand_write else None,
            hand_confirmed_ns=self.hand_confirmed_ns,
            overcurrent=self.overcurrent,
        )


class OperationCancelled(RuntimeError):
    """本次操作未完成；确认停止且无硬故障时可保留设备会话。"""


class FeedbackUnavailable(OperationCancelled):
    """可信反馈暂不可用，由调用方按当前流程决定等待或停止。"""


class HandOvercurrent(FeedbackUnavailable):
    """手部已触发保护，后续运动需操作者重新授权。"""


class HomePathRejected(ValueError):
    """机械臂回位轨迹超出运动约束。"""


class HomeTimeout(OperationCancelled):
    """HOME 主动判定本次预算耗尽；操作未完成，仍须确认停止。"""


class CommandExpired(OperationCancelled):
    """命令未能在租约内提交；不代表设备 SDK 故障。"""


class HandCommandUnconfirmed(OperationCancelled):
    """XHand 写入未在期限内确认，或进程返回值与本次 SDK 回执不符。"""


class RobotError(RuntimeError):
    """设备或执行器失败，调用方须终止本次运行。"""


@dataclass(frozen=True, slots=True)
class RobotState:
    arm: np.ndarray
    hand: np.ndarray | None

    def arm_fresh(self, config: XArm7Config, now_ns: int) -> bool:
        return sample_is_fresh(self.arm["timestamp_ns"][0], config.feedback_max_age_s, now_ns)

    def feedback_issue(self, arm: XArm7Config, hand: XHandConfig, *, now_ns: int | None = None) -> str | None:
        now = time.monotonic_ns() if now_ns is None else now_ns
        if not self.arm_fresh(arm, now):
            return "arm_feedback_stale"
        if hand.enabled:
            if self.hand is None:
                return "hand_feedback_unavailable"
            if not sample_is_fresh(self.hand["timestamp_ns"][0], hand.feedback_max_age_s, now):
                return "hand_timestamp_ns_unavailable_or_stale"
        return None

    def require_feedback(self, arm: XArm7Config, hand: XHandConfig, *, stage="device feedback") -> None:
        if issue := self.feedback_issue(arm, hand):
            raise FeedbackUnavailable(f"{stage}: {issue}")

    def sampled_since(self, after_ns: int | None, *, hand_enabled: bool) -> bool:
        return after_ns is None or (
            int(self.arm["timestamp_ns"][0]) >= after_ns
            and (not hand_enabled or (self.hand is not None and int(self.hand["timestamp_ns"][0]) >= after_ns))
        )
