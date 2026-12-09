from dataclasses import asdict, dataclass, field

import numpy as np

from dexmani_real.robot.model import (
    ARM_JOINT_SHAPE,
    HAND_JOINT_SHAPE,
    XARM7_JOINT_NAMES,
    XHAND_SDK_JOINT_NAMES,
)

# 设备 owner 检查目标租期；它不代表物理停止延迟。
COMMAND_LEASE_NS = 2_000_000_000
# 当前关节范围内 float32 反馈的位置舍入容差（rad），不适用于外部目标。
FEEDBACK_POSITION_ROUNDOFF_RAD = 1e-6


@dataclass(frozen=True)
class RobotCommand:
    arm_qpos: np.ndarray | None = None
    hand_qpos: np.ndarray | None = None
    arm_hold: bool = False  # 从当前伺服参考减速到零并保持，不退出 Mode 1。

    def __post_init__(self):
        if self.arm_qpos is None and self.hand_qpos is None and not self.arm_hold:
            raise ValueError("command requires an actuator target")
        if self.arm_hold and self.arm_qpos is not None:
            raise ValueError("arm hold cannot carry a position target")
        for name in ("arm_qpos", "hand_qpos"):
            value = getattr(self, name)
            if value is not None:
                value = np.array(value, dtype=np.float64, copy=True)
                value.flags.writeable = False
                object.__setattr__(self, name, value)


@dataclass
class HandWrite:
    """One host SDK invocation. A returned error object can still mean unknown delivery."""

    reply_ns: int | None = None
    return_code: int | None = None


@dataclass
class CommandSubmission:
    """记录两台设备各自的提交边界，供 Raw、故障记录和时序诊断使用。"""

    attempt_ns: int
    expires_ns: int
    command: RobotCommand
    arm_expires_ns: int
    stage: str = "validation"
    arm_published_ns: int | None = None
    arm_publication_uncertain: bool = False
    hand_feedback_timestamp_ns: int | None = None
    hand_deadline_ns: int | None = None
    hand_writes: list[HandWrite] = field(default_factory=list)
    hand_confirmed: bool = False

    @property
    def action_timing(self) -> tuple[int, int]:
        """Host timestamps of the mailbox publication and the confirmed SDK write."""
        reply = self.hand_writes[-1].reply_ns if self.hand_confirmed and self.hand_writes else None
        return self.arm_published_ns or 0, reply or 0

    @property
    def arm_status(self) -> str | None:
        if self.arm_publication_uncertain:
            return None
        if self.arm_published_ns is not None:
            return "published_to_mailbox"
        return "not_submitted" if self.command.arm_qpos is not None or self.command.arm_hold else "not_requested"

    @property
    def hand_status(self) -> str:
        if self.command.hand_qpos is None:
            return "not_requested"
        if self.hand_confirmed:
            return "sdk_reply_received"
        if self.hand_writes:
            return "write_attempted_unconfirmed"
        if self.stage in {"hand_validation", "hand_feedback", "hand_submission"}:
            return "rejected_before_write"
        return "not_attempted"

    @property
    def outcome(self) -> str:
        arm, hand = self.arm_status, self.hand_status
        if arm is None or hand == "write_attempted_unconfirmed":
            return "submission_unknown"
        if arm != "not_submitted" and hand in {"sdk_reply_received", "not_requested"}:
            return "complete_submission"
        if self.arm_published_ns is not None or self.hand_confirmed:
            return "partial_submission"
        return "rejected_before_any_submission"

    def failure_event(self, error: BaseException) -> dict:
        def positions(target):
            if target is None:
                return None
            # Preserve malformed shapes and non-finite inputs in strict JSON.
            if np.isfinite(target).all():
                return target.tolist()
            values = target.astype(object)
            invalid = ~np.isfinite(target)
            values[invalid] = target[invalid].astype(str)
            return values.tolist()

        return {
            "attempt_ns": self.attempt_ns, "expires_ns": int(self.expires_ns),
            "arm_joint_names": XARM7_JOINT_NAMES, "hand_joint_names": XHAND_SDK_JOINT_NAMES,
            "arm_expires_ns": self.arm_expires_ns,
            "requested_arm_rad": positions(self.command.arm_qpos), "arm_hold": bool(self.command.arm_hold),
            "requested_hand_rad": positions(self.command.hand_qpos), "arm_status": self.arm_status,
            "arm_published_ns": self.arm_published_ns, "hand_status": self.hand_status,
            "hand_feedback_timestamp_ns": self.hand_feedback_timestamp_ns,
            "hand_deadline_ns": int(self.hand_deadline_ns) if self.hand_deadline_ns is not None else None,
            "hand_writes": [asdict(write) for write in self.hand_writes],
            "outcome": self.outcome, "failure_stage": self.stage,
            "exception_type": type(error).__name__, "message": str(error),
        }


class OperationCancelled(RuntimeError):
    """本次操作未完成；确认停止且无硬故障时可保留设备会话。"""


class FeedbackUnavailable(OperationCancelled):
    """可信反馈暂不可用，由调用方按当前流程决定等待或停止。"""


class HomeTimeout(OperationCancelled):
    """HOME 主动判定本次预算耗尽；操作未完成，仍须确认停止。"""


class CommandExpired(OperationCancelled):
    """命令未能在租约内提交；不代表设备 SDK 故障。"""


class HandCommandUnconfirmed(OperationCancelled):
    """XHand 已尝试提交命令，未在期限内得到确认。"""


class HandTargetRejected(ValueError):
    """XHand 目标在发送前被拒绝。"""


class PositionLimitError(ValueError):
    """机械臂目标或参考轨迹越过操作位置限位。"""


class RobotError(RuntimeError):
    """设备或执行器失败，调用方须终止本次运行。"""


def validate_arm_target(qpos, lower, upper) -> np.ndarray:
    target = np.asarray(qpos, dtype=np.float64)
    if target.shape != ARM_JOINT_SHAPE:
        raise ValueError("arm target must have shape (7,)")
    if not np.all(np.isfinite(target)):
        raise ValueError("arm target must be finite")
    if np.any(target < lower) or np.any(target > upper):
        raise PositionLimitError("arm target violates joint limits")
    return target


def arm_reference_from_feedback(qpos, lower, upper) -> np.ndarray:
    """由实测反馈生成规划起点；仅归一边界附近的 float32 微小越界。"""
    lower, upper = np.asarray(lower), np.asarray(upper)
    feedback = validate_arm_target(
        qpos, lower - FEEDBACK_POSITION_ROUNDOFF_RAD, upper + FEEDBACK_POSITION_ROUNDOFF_RAD,
    )
    return np.clip(feedback, lower, upper)


def hand_reference_from_feedback(qpos, lower, upper) -> np.ndarray:
    """仅归一实测手部参考的舍入越界，原反馈保持不变。"""
    lower, upper = np.asarray(lower), np.asarray(upper)
    feedback = validate_hand_target(
        qpos, lower - FEEDBACK_POSITION_ROUNDOFF_RAD, upper + FEEDBACK_POSITION_ROUNDOFF_RAD,
    )
    return np.clip(feedback, lower, upper)


def validate_hand_qpos(qpos) -> np.ndarray:
    target = np.asarray(qpos, dtype=np.float64)
    if target.shape != HAND_JOINT_SHAPE:
        raise ValueError(f"XHand qpos requires shape {HAND_JOINT_SHAPE} in SDK order (got {target.shape})")
    finite = np.isfinite(target)
    if not finite.all():
        joints = ", ".join(f"{XHAND_SDK_JOINT_NAMES[i]}={target[i]:g}" for i in np.flatnonzero(~finite))
        raise ValueError(f"XHand qpos has non-finite joints: {joints}")
    return target


def validate_hand_target(qpos, lower, upper) -> np.ndarray:
    try:
        target = validate_hand_qpos(qpos)
    except (TypeError, ValueError) as exc:
        raise HandTargetRejected(str(exc)) from exc
    lower, upper = np.asarray(lower), np.asarray(upper)
    outside = (target < lower) | (target > upper)
    if outside.any():
        joints = ", ".join(
            f"{XHAND_SDK_JOINT_NAMES[i]}={target[i]:.12g} not in [{lower[i]:.12g}, {upper[i]:.12g}] rad"
            for i in np.flatnonzero(outside)
        )
        raise HandTargetRejected(f"XHand target violates position limits: {joints}")
    return target
