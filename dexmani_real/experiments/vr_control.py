"""示教和专家接管的共同提交规则。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from dexmani_real.actions import ActionRequest
from dexmani_real.robots.commands import HandFeedbackGap

if TYPE_CHECKING:
    from dexmani_real.experiments.episode import Episode
    from dexmani_real.observations import snapshot as obs
    from dexmani_real.robots.commands import CommandSubmission
    from dexmani_real.robots.state import RobotState
    from dexmani_real.teleoperators.vr.tracking import VRWait
    from dexmani_real.teleoperators.vr.vr_teleoperator import TeleopAction


def skip_vr_frame(episode: Episode, reason: VRWait) -> bool:
    """等待建锚时保持已由调用方管理。跟踪中只有原目标仍有效才允许等待下一拍。"""
    episode.skip(f"vr_{reason}")
    if reason == "wait":
        return True
    if reason in ("gap", "invalid"):
        episode.mark_gap()
    return reason != "tracking_lost" and episode.teleoperator.can_wait(episode.targets)


def submit_vr_target(
    episode: Episode,
    row: obs.Observation,
    target: TeleopAction,
    initial: RobotState | None,
    *,
    source: Literal["teleop", "expert"],
    expires_ns: int | None,
) -> CommandSubmission | Literal["wait", "hand_feedback", "tracking_lost"]:
    """示教和接管共用提交与缺口判定。只有示教允许按原租期重发，成功后的计数和参考由调用方更新。"""
    if expires_ns is None:
        episode.skip("target_expiring")
        return "wait" if episode.finished else "tracking_lost"
    command = target.command
    if command is None:
        # 接管拒解应重新锚定，绝不能重发策略目标。
        if source != "teleop":
            raise ValueError("expert takeover requires a new target")
        episode.skip("target_rejected")
        previous = episode.targets.last
        if previous is None:
            episode.teleoperator.clear()
            return "wait"
        if not episode.teleoperator.can_wait(episode.targets):
            return "tracking_lost"
        command, expires_ns = previous.command, previous.arm_expires_ns
    try:
        submission = episode.submit_target(
            command,
            request=ActionRequest(source, target.request, mapping=target.anchor_mode, resend=target.command is None),
            stream_from=row,
            arm_expires_ns=expires_ns,
            initial_state=initial,
        )
    except HandFeedbackGap:
        episode.skip("hand_feedback")
        return "hand_feedback"
    if submission is not None:
        return submission
    episode.mark_gap()
    return "wait" if episode.teleoperator.can_wait(episode.targets) else "hand_feedback"
