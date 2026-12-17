from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from dexmani_real.geometry.robot_model import XARM7_JOINT_NAMES, XHAND_SDK_JOINT_NAMES

# 设备 owner 检查目标租期；它不代表物理停止延迟。
COMMAND_LEASE_NS = 2_000_000_000


@dataclass(slots=True)
class TargetDeadline:
    """本轮最近一次完整提交的目标期限。只有提交方写入，调度和恢复流程只读。"""

    expires_ns: int | None = None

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


ARM_HOLD = RobotCommand(arm_hold=True)


@dataclass
class HandWrite:
    """One host SDK invocation. A returned error object can still mean unknown delivery."""

    reply_ns: int | None = None
    return_code: int | None = None


@dataclass(frozen=True, slots=True)
class HoldResult:
    """手部保持的单次回执。仅正常回执以父进程确认时刻作为恢复下限。"""

    status: Literal["unconfirmed", "overcurrent", "acknowledged"] = "unconfirmed"
    confirmed_ns: int | None = None


@dataclass
class CommandSubmission:
    """记录两台设备各自的提交边界，供 Raw 与故障记录使用。"""

    attempt_ns: int
    expires_ns: int
    command: RobotCommand
    arm_expires_ns: int
    stage: str = "validation"
    arm_published_ns: int | None = None
    hand_feedback_timestamp_ns: int | None = None
    hand_deadline_ns: int | None = None
    hand_writes: list[HandWrite] = field(default_factory=list)
    hand_confirmed: bool = False

    @property
    def action_timing(self) -> tuple[int, int]:
        """Host timestamps of the mailbox publication and the confirmed SDK write."""
        reply = self.hand_writes[-1].reply_ns if self.hand_confirmed and self.hand_writes else None
        return self.arm_published_ns or 0, reply or 0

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
        if self.hand_confirmed or isinstance(error, HandReplyLate):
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
            outcome = "complete_submission"
        elif self.arm_published_ns is not None or self.hand_confirmed:
            outcome = "partial_submission"
        else:
            outcome = "rejected_before_any_submission"

        return {
            "attempt_ns": self.attempt_ns,
            "expires_ns": int(self.expires_ns),
            "arm_joint_names": XARM7_JOINT_NAMES,
            "hand_joint_names": XHAND_SDK_JOINT_NAMES,
            "arm_expires_ns": self.arm_expires_ns,
            "requested_arm_rad": _json_positions(self.command.arm_qpos),
            "arm_hold": bool(self.command.arm_hold),
            "requested_hand_rad": _json_positions(self.command.hand_qpos),
            "arm_status": arm,
            "arm_published_ns": self.arm_published_ns,
            "hand_status": hand,
            "hand_feedback_timestamp_ns": self.hand_feedback_timestamp_ns,
            "hand_deadline_ns": int(self.hand_deadline_ns) if self.hand_deadline_ns is not None else None,
            "hand_writes": [asdict(write) for write in self.hand_writes],
            "outcome": outcome,
            "failure_stage": self.stage,
            "exception_type": type(error).__name__,
            "message": str(error),
        }


def _json_positions(target: np.ndarray | None):
    """畸形输入也保留形状，NaN 和无穷值用字符串写入严格 JSON。"""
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


class HomeTimeout(OperationCancelled):
    """HOME 主动判定本次预算耗尽；操作未完成，仍须确认停止。"""


class CommandExpired(OperationCancelled):
    """命令未能在租约内提交；不代表设备 SDK 故障。"""


class HandReplyLate(CommandExpired):
    """SDK 按时写入成功，控制进程核实本次回执时已过提交期限。"""


class HandCommandUnconfirmed(OperationCancelled):
    """XHand 写入未在期限内确认，或进程返回值与本次 SDK 回执不符。"""


class RobotError(RuntimeError):
    """设备或执行器失败，调用方须终止本次运行。"""
