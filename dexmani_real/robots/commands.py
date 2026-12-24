"""臂手目标与提交回执。分别记录发布和设备确认，便于还原部分提交。"""

from __future__ import annotations

import time
from dataclasses import KW_ONLY, asdict, dataclass, field

import numpy as np

from dexmani_real.configs.real import XArm7Config, XHandConfig
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF, XARM7_JOINT_NAMES, XHAND_SDK_JOINT_NAMES
from dexmani_real.robots.xhand.feedback import OVERCURRENT_WARNING_CODE
from dexmani_real.utils.timing import sample_is_fresh

# 设备 owner 检查目标租期；它不代表物理停止延迟。
COMMAND_LEASE_NS = 2_000_000_000
ARM_RECEIPT_FIELDS = (
    ("arm_taken_ns", "i8"),
    ("servo_started_ns", "i8"),
    ("servo_returned_ns", "i8"),
    ("servo_ok", "?"),
)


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
    """流式控制只提交臂目标、臂手联合目标或臂制动。手部保持和 HOME 独立确认。"""

    arm_qpos: np.ndarray | None = None
    hand_qpos: np.ndarray | None = None
    arm_hold: bool = False  # 从当前伺服参考减速到零并保持，不退出 Mode 1。

    def __post_init__(self):
        if self.arm_hold:
            if self.arm_qpos is not None or self.hand_qpos is not None:
                raise ValueError("arm hold cannot carry a position target")
            return
        if self.arm_qpos is None:
            raise ValueError("streaming requires an arm target or an explicit arm hold")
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


def check_target_steps(
    delta: np.ndarray, speeds: np.ndarray, *, dt_s: float, first_row: int | None = None
) -> np.ndarray:
    limits = speeds * dt_s
    steps = np.abs(delta)
    # 只为关节角减法和时钟换算留浮点余量。
    outside = ~np.isfinite(steps) | (steps > limits + 1e-9)
    if outside.any():
        index = outside.argmax()
        row, joint = divmod(index, len(speeds))
        name = (*XARM7_JOINT_NAMES, *XHAND_SDK_JOINT_NAMES)[joint]
        location = "" if first_row is None else f" at row {first_row + row}"
        raise ValueError(
            f"target step{location}: {name} changed by {steps.flat[index]:.6g} rad, "
            f"limit {limits[joint]:.6g} rad in {dt_s * 1000:.3f} ms"
        )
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
    hand_writes: list[HandWrite] = field(default_factory=list)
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
    arm_tracking: dict[str, int | np.ndarray] = field(default_factory=dict)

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
        return self.feedback_overcurrent or any(w.return_code == OVERCURRENT_WARNING_CODE for w in self.hand_writes)

    def _arm_status(self, error: BaseException) -> str | None:
        if self.arm_published_ns is not None:
            return "published_to_mailbox"
        # 中断可能发生在邮箱更新和返回时间戳之间，不能推断目标未发布。
        if self.stage == "arm_publication" and not isinstance(error, Exception):
            return None
        return "not_submitted"

    def _hand_status(self, error: BaseException) -> str | None:
        if self.command.hand_qpos is None:
            return "not_requested"
        if self.hand_confirmed_ns is not None:
            return "sdk_reply_received"
        if self.hand_writes:
            return "write_attempted_unconfirmed"
        if self.stage == "hand_submission" and isinstance(error, HandCommandUnconfirmed):
            return None  # 进程称已提交，但本次 SDK 写入记录缺失。
        if self.stage in {"hand_validation", "hand_feedback", "hand_submission"}:
            return "rejected_before_write"
        return "not_attempted"

    def failure_event(self, error: BaseException) -> dict:
        """按实际发生的邮箱发布和 SDK 写入判定提交结果。"""
        arm = self._arm_status(error)
        hand = self._hand_status(error)
        if arm is None or hand in (None, "write_attempted_unconfirmed"):
            outcome = "submission_unknown"
        elif arm == "published_to_mailbox" and hand in {"sdk_reply_received", "not_requested"}:
            # 副作用齐全也可能因确认超时或最终检查取消，不能与成功的动作标签混用。
            outcome = "rejected_after_submission"
        elif self.arm_published_ns is not None or self.hand_confirmed_ns is not None:
            outcome = "partial_submission"
        else:
            outcome = "rejected_before_any_submission"

        return {
            "command_id": self.command_id,
            "attempt_ns": self.attempt_ns,
            "submit_by_ns": int(self.submit_by_ns),
            "arm_joint_names": XARM7_JOINT_NAMES,
            "hand_joint_names": XHAND_SDK_JOINT_NAMES,
            "arm_expires_ns": self.arm_expires_ns,
            "requested_arm_rad": json_positions(self.command.arm_qpos),
            "arm_hold": bool(self.command.arm_hold),
            "requested_hand_rad": json_positions(self.command.hand_qpos),
            "arm_status": arm,
            **{k: json_positions(v) if isinstance(v, np.ndarray) else v for k, v in self.arm_tracking.items()},
            "arm_published_ns": self.arm_published_ns,
            "hand_status": hand,
            "overcurrent": self.overcurrent,
            "hand_request_id": self.hand_request_id,
            "hand_confirmed_ns": self.hand_confirmed_ns,
            "hand_feedback_timestamp_ns": self.hand_feedback_timestamp_ns,
            "hand_writes": [asdict(write) for write in self.hand_writes],
            "outcome": outcome,
            "failure_stage": self.stage,
            "exception_type": type(error).__name__,
            "message": str(error),
        }


def json_positions(target: np.ndarray | None):
    if target is None:
        return None
    invalid = ~np.isfinite(target)
    if not invalid.any():
        return target.tolist()
    values = target.astype(object)
    values[invalid] = target[invalid].astype(str)
    return values.tolist()


class OperationCancelled(RuntimeError):
    """本次操作未完成；确认停止且无硬故障时可保留设备会话。"""


class FeedbackUnavailable(OperationCancelled):
    """可信反馈暂不可用，由调用方按当前流程决定等待或停止。"""


class HandFeedbackGap(FeedbackUnavailable):
    """本次写入前出现反馈缺口，在线跟随可等待新反馈重新对齐。"""


class HandOvercurrent(FeedbackUnavailable):
    """手部已触发保护，后续运动需操作者重新授权。"""


class HomeTimeout(OperationCancelled):
    """HOME 主动判定本次预算耗尽；操作未完成，仍须确认停止。"""


class CommandExpired(OperationCancelled):
    """命令未能在租约内提交；不代表设备 SDK 故障。"""


class HandReplyLate(CommandExpired):
    """SDK 按时写入成功，控制进程核实本次回执时已过提交期限。"""

    def __init__(self, confirmed_ns: int, deadline_ns: int):
        self.confirmed_ns = confirmed_ns
        super().__init__(f"XHand stream confirmation missed deadline ({confirmed_ns=}, {deadline_ns=})")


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
