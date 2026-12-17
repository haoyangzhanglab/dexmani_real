from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from dexmani_real.geometry.robot_model import ARM_DOF, HAND_DOF, XARM7_JOINT_NAMES, XHAND_SDK_JOINT_NAMES

# 设备 owner 检查目标租期；它不代表物理停止延迟。
COMMAND_LEASE_NS = 2_000_000_000


@dataclass(slots=True)
class CommandStream:
    """一次流式控制的周期和最近完整提交。Robot 独占更新，调度和恢复流程只读。"""

    period_ns: int = 0
    last: CommandSubmission | None = None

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


def check_target_steps(delta: np.ndarray, speeds: np.ndarray, *, dt_s: float, first_row: int | None = None) -> None:
    """单次联合目标或整段回放的相邻差值。只检查目标变化，不推断实测速度。"""
    limits = speeds * dt_s
    steps = np.abs(np.atleast_2d(delta))
    # 只为关节角减法和时钟换算留浮点余量。
    outside = ~np.isfinite(steps) | (steps > limits + 1e-9)
    if outside.any():
        row, joint = np.unravel_index(outside.argmax(), outside.shape)
        name = (*XARM7_JOINT_NAMES, *XHAND_SDK_JOINT_NAMES)[joint]
        location = "" if first_row is None else f" at row {first_row + row}"
        raise ValueError(
            f"target step{location}: {name} changed by {steps[row, joint]:.6g} rad, "
            f"limit {limits[joint]:.6g} rad in {dt_s * 1000:.3f} ms"
        )


@dataclass
class HandWrite:
    """One host SDK invocation. A returned error object can still mean unknown delivery."""

    reply_ns: int | None = None
    return_code: int | None = None
    started_ns: int | None = None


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
    hand_confirmed_ns: int | None = None

    @property
    def action_timing(self) -> tuple[int, int]:
        """只有完整臂手提交才有动作时间。等待行的零值由 Raw 写入端生成。"""
        published = self.arm_published_ns
        reply = self.hand_writes[-1].reply_ns if self.hand_writes else None
        if self.stage != "complete" or self.command.hand_qpos is None or self.hand_confirmed_ns is None:
            raise ValueError("action timing requires a complete arm and hand submission")
        if published is None or reply is None:
            raise ValueError("missing arm publication or hand SDK reply timestamp")
        return published, reply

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
        if self.hand_confirmed_ns is not None or isinstance(error, HandReplyLate):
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
            "attempt_ns": self.attempt_ns,
            "expires_ns": int(self.expires_ns),
            "arm_joint_names": XARM7_JOINT_NAMES,
            "hand_joint_names": XHAND_SDK_JOINT_NAMES,
            "arm_expires_ns": self.arm_expires_ns,
            "requested_arm_rad": json_positions(self.command.arm_qpos),
            "arm_hold": bool(self.command.arm_hold),
            "requested_hand_rad": json_positions(self.command.hand_qpos),
            "arm_status": arm,
            "arm_published_ns": self.arm_published_ns,
            "hand_status": hand,
            "hand_confirmed_ns": error.confirmed_ns if isinstance(error, HandReplyLate) else self.hand_confirmed_ns,
            "hand_feedback_timestamp_ns": self.hand_feedback_timestamp_ns,
            "hand_deadline_ns": int(self.hand_deadline_ns) if self.hand_deadline_ns is not None else None,
            "hand_writes": [asdict(write) for write in self.hand_writes],
            "outcome": outcome,
            "failure_stage": self.stage,
            "exception_type": type(error).__name__,
            "message": str(error),
        }


def json_positions(target: np.ndarray | None):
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

    def __init__(self, confirmed_ns: int, deadline_ns: int):
        self.confirmed_ns = confirmed_ns
        super().__init__(f"XHand stream confirmation missed deadline ({confirmed_ns=}, {deadline_ns=})")


class HandCommandUnconfirmed(OperationCancelled):
    """XHand 写入未在期限内确认，或进程返回值与本次 SDK 回执不符。"""


class RobotError(RuntimeError):
    """设备或执行器失败，调用方须终止本次运行。"""
