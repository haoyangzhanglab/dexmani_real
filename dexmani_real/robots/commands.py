from __future__ import annotations

from dataclasses import KW_ONLY, asdict, dataclass
import numpy as np
from dexmani_real.kinematics.robot_model import ARM_DOF, ARM_HAND_JOINT_NAMES, HAND_DOF
from dexmani_real.robots.xhand.feedback import OVERCURRENT_WARNING_CODE
from dexmani_real.utils import error_detail, fields, require, require_value

# 臂控制进程在伺服下发前检查租期，停稳时间以实测为准。
COMMAND_LEASE_NS = 2_000_000_000
ARM_RECEIPT_FIELDS = fields("arm_taken_ns servo_started_ns servo_returned_ns", "i8") + [("servo_ok", "?")]

@dataclass(slots=True)
class CommandStream:
    """一次流式控制的周期和最近完整提交。XArm7XHand 独占更新，调度和恢复流程只读。"""

    period_ns: int = 0
    last: CommandSubmission | None = None

    @property
    def last_joint_submission(self) -> CommandSubmission | None:
        # 保持会打断连续限速，不能跨过它追溯更早的臂手目标。
        last = self.last
        return last if last is not None and last.command.hand_qpos is not None else None

    def limit(self, deadline_ns: int) -> int:
        # 新请求须在旧目标过期前完成提交。
        return min(self.last.arm_expires_ns, deadline_ns) if self.last else deadline_ns

    def expired(self, now_ns: int) -> bool:
        return self.last is not None and now_ns >= self.last.arm_expires_ns

@dataclass(frozen=True, slots=True)
class RobotCommand:
    arm_qpos: np.ndarray | None = None
    hand_qpos: np.ndarray | None = None
    arm_hold: bool = False  # 从当前伺服参考减速到零并保持，不退出 Mode 1。

    def __post_init__(self):
        require(self.arm_hold == (self.arm_qpos is None), "expected either a position target or explicit arm hold")
        require(not self.arm_hold or self.hand_qpos is None, "arm hold cannot carry a hand target")
        for name in ("arm_qpos", "hand_qpos"):
            if (value := getattr(self, name)) is not None:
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
    outside = ~np.isfinite(steps) | (steps > limits + 1e-9)  # 只为关节角减法和时钟换算留浮点余量。
    if outside.any():
        index = outside.argmax()
        row, joint = divmod(index, len(speeds))
        name = ARM_HAND_JOINT_NAMES[joint]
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
    hand_feedback_ns: int | None = None
    hand_write: HandWrite | None = None
    hand_request_id: int = 0
    hand_error_reply: bool = False  # 子进程对本次请求返回了错误，是否进入 SDK 另看 hand_write。
    hand_confirmed_ns: int | None = None

    @property
    def hand_submission_unknown(self) -> bool:
        if self.hand_confirmed_ns is not None:
            return False
        return self.hand_write is not None or (self.hand_request_id > 0 and not self.hand_error_reply)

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

    @property
    def hand_target(self):
        return self.command.hand_qpos

    def observe_hand(self, frame: np.void | None) -> None:
        # 复查可补充过流证据，不能延长首次反馈的有效期。
        frame = require_value(frame, "missing hand feedback for position command", FeedbackUnavailable)
        if self.hand_feedback_ns is None:
            self.hand_feedback_ns = int(frame["timestamp_ns"])
        self.feedback_overcurrent |= bool(frame["overcurrent"])

    @property
    def overcurrent(self) -> bool:
        # RPC 确认丢失时仍保留已收到的 SDK 告警。
        return self.feedback_overcurrent or (
            self.hand_write is not None and self.hand_write.return_code == OVERCURRENT_WARNING_CODE
        )

    def failure_event(self, error: BaseException) -> dict:
        """邮箱发布只证明臂目标可见。手部 SDK 进入、回包和本进程确认分别记录。"""
        published = self.arm_published_ns is not None
        if published:
            arm_status: str | None = "published_to_mailbox"
        elif self.stage == "arm_publication" and not isinstance(error, Exception):
            arm_status = None
        else:
            arm_status = "not_submitted"

        hand_unknown = self.hand_submission_unknown
        if self.hand_target is None:
            hand_status: str | None = "not_requested"
        elif self.hand_confirmed_ns is not None:
            hand_status = "sdk_reply_received"
        elif hand_unknown:
            hand_status = "write_attempted_unconfirmed" if self.hand_write else None
        else:
            hand_status = "rejected_before_write" if self.stage.startswith("hand_") else "not_attempted"

        if arm_status is None or hand_unknown:
            outcome = "submission_unknown"
        elif published and hand_status in ("sdk_reply_received", "not_requested"):
            outcome = "rejected_after_submission"
        else:
            outcome = (
                "partial_submission"
                if published or self.hand_confirmed_ns is not None
                else "rejected_before_any_submission"
            )

        keys = (
            "command_id", "attempt_ns", "submit_by_ns", "arm_published_ns",
            "hand_request_id", "hand_confirmed_ns", "overcurrent",
        )
        event = error_detail(self.stage, error) | {k: getattr(self, k) for k in keys}
        return dict(
            event,
            outcome=outcome,
            arm_status=arm_status,
            arm_hold=self.command.arm_hold,
            hand_status=hand_status,
            arm_target_rad=target_values(self.command.arm_qpos),
            hand_target_rad=target_values(self.hand_target),
            hand_write=asdict(self.hand_write) if self.hand_write else None,
        )

def target_values(q):
    return [float(v) if np.isfinite(v) else None for v in q.flat] if q is not None else None

class OperationCancelled(RuntimeError):
    """本次操作未完成；确认停止且无硬故障时可保留设备会话。"""

class FeedbackUnavailable(OperationCancelled):
    """可信反馈暂不可用，由调用方按当前流程决定等待或停止。"""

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
    arm: np.void
    hand: np.void | None

    def sampled_since(self, after_ns: int) -> bool:
        return int(self.arm["timestamp_ns"]) >= after_ns and (
            self.hand is None or int(self.hand["timestamp_ns"]) >= after_ns
        )
