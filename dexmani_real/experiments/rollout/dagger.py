import time
from collections.abc import Sequence
from typing import Literal

from dexmani_real.actions import ActionRequest
from dexmani_real.observations import snapshot as obs

ControlPhase = Literal["RUNNING", "TAKEOVER_PENDING", "EXPERT", "EXPERT_PAUSED", "RETURN_PENDING", "RETURNING"]
HUMAN_PHASES = ("TAKEOVER_PENDING", "EXPERT", "EXPERT_PAUSED")
RETURN_PHASES = ("RETURN_PENDING", "RETURNING")


def handle_intervention(trial, signals: Sequence[str]) -> None:
    if not trial.teleoperator or trial.finished:
        return
    human, paused = trial.phase in HUMAN_PHASES, trial.phase == "EXPERT_PAUSED"
    if "space" in signals and human:
        if not paused:
            trial.event("clutch")
            trial.begin_hold("EXPERT_PAUSED")
        return
    if "v" not in signals or trial.clock.started_ns is None or (trial.demo and not paused):
        return
    if trial.motion.stop_signal.is_set() or trial.should_end():
        return
    trial.event("vr_operator_v")
    if human and not paused:
        trial.begin_hold("RETURN_PENDING")
        return
    trial.waiting_since_ns = None
    trial.begin_hold("TAKEOVER_PENDING")


def run_expert_tick(trial, *, due: bool) -> None:
    op, recovery = trial.teleoperator, trial.recovery
    active = trial.phase == "EXPERT"
    if not due:
        if trial.phase == "TAKEOVER_PENDING" and not trial.robot.arm_hold_pending:
            recovery.observe()
        return
    paused = trial.phase == "EXPERT_PAUSED"
    if not active and not paused and trial.robot.arm_hold_pending:
        return trial.skip("takeover_pending")
    row = obs.read_vr_observation(trial.channels, trial.robot, tick=trial.tick)
    row.require_feedback(trial.runtime.arm, trial.runtime.hand)
    if issue := trial.recording_camera_issue():
        return trial.truncate_recording(issue)
    if paused:
        return trial.skip("expert_paused")
    if issue := op.packet_issue(row):
        if trial.demo and active:
            return trial.stop(issue)
        result = op.missing_packet()
    else:
        result = op.follow(row, None if active else recovery)
    # IK 期间可能已交还策略。重新核对控制权和来源时效，拒解也不能跳过这一步。
    if trial.control_changed() or trial.should_end():
        return trial.skip("control_changed")
    if not isinstance(result, str) and op.packet_issue(row):
        result = "tracking_lost"
    if isinstance(result, str):
        trial.skip(f"vr_{result}")
        if result in ("gap", "invalid"):
            trial.mark_gap()
        if result == "tracking_lost" or (result != "wait" and not op.can_wait(trial.targets)):
            trial.begin_hold("EXPERT_PAUSED")
        return
    target, initial = result
    if not active and initial is None:
        return trial.skip("vr_wait")
    trial.check_motion()
    row.require_feedback(trial.runtime.arm, trial.runtime.hand)
    if issue := trial.recording_camera_issue():
        return trial.truncate_recording(issue)
    expires = op.deadline(trial.targets, row.control_timestamp_ns, row.vr)
    if expires is None:
        trial.skip("target_expiring")
        return trial.begin_hold("EXPERT_PAUSED")
    request = ActionRequest("teleop" if trial.demo else "expert", target.request, target.anchor_mode)
    submission = trial.submit_target(target.command, expires, request, origin=row, state=initial)
    if submission is None:
        trial.mark_gap()
        if not op.can_wait(trial.targets):
            trial.begin_hold("EXPERT_PAUSED")
        return
    op.commit(submission, target)
    if trial.demo and not trial.expert_submissions:
        trial.session.audio.play("遥操作启动.wav")
    trial.expert_submissions += 1
    if not trial.finished and not active:
        trial.event("vr_anchored")
        trial.set_phase("EXPERT")


def observe_return(rollout, row=None):
    """首次停稳后才允许预测，交还首步还要用求解后复核的实测。"""
    if (state := rollout.recovery.observe(row)) is not None:
        if row is not None:
            rollout.set_phase("RETURNING")
            # 停稳当拍就可能因首步不可行退回等待，下一次尝试不能重新计时。
            if rollout.waiting_since_ns is None:
                rollout.waiting_since_ns = time.monotonic_ns()
        return state
    if rollout.phase == "RETURNING":
        rollout.begin_hold("RETURN_PENDING")
    return None
