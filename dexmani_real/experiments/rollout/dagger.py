from collections.abc import Sequence
from typing import Literal
import numpy as np
from dexmani_real.actions import ActionRequest
from dexmani_real.observations import snapshot as obs
from dexmani_real.ui.audio import play_wav

ControlPhase = Literal["RUNNING", "TAKEOVER_PENDING", "EXPERT", "EXPERT_PAUSED", "RETURN_PENDING", "RETURNING"]
HUMAN_PHASES = ("TAKEOVER_PENDING", "EXPERT", "EXPERT_PAUSED")
RETURN_PHASES = ("RETURN_PENDING", "RETURNING")

# Adapted from LeRobot DAgger's (state, event) transitions.
# Only the control thread consumes transitions. A request to switch must brake before re-anchoring.
SWITCH: dict[ControlPhase, ControlPhase] = {
    "RUNNING": "TAKEOVER_PENDING", "RETURN_PENDING": "TAKEOVER_PENDING", "RETURNING": "TAKEOVER_PENDING",
    "EXPERT_PAUSED": "TAKEOVER_PENDING", "TAKEOVER_PENDING": "RETURN_PENDING", "EXPERT": "RETURN_PENDING",
}

def handle_intervention(trial, signals: Sequence[str]) -> None:
    phase = trial.phase
    if not trial.teleoperator or trial.reason:
        return
    if "space" in signals and phase in HUMAN_PHASES:
        trial.begin_hold("EXPERT_PAUSED", event="clutch")
    elif ("v" in signals and trial.clock.started_ns is not None and not trial.motion.stop_signal.is_set()
          and (not trial.demo or phase == "EXPERT_PAUSED")):
        trial.begin_hold(SWITCH[phase], event="vr_operator_v")

def run_expert_tick(trial) -> None:
    op = trial.teleoperator
    if trial.phase == "TAKEOVER_PENDING" and trial.robot.arm_hold_pending:
        return trial.skip("takeover_pending")
    row = obs.read_vr_observation(trial.streams, trial.robot, tick=trial.tick)
    trial.robot.require_feedback(row)
    if trial.recording_camera_issue():
        return
    if trial.phase == "EXPERT_PAUSED":
        return trial.skip("expert_paused")
    if issue := op.packet_issue(row):
        if trial.demo and trial.phase == "EXPERT":
            return trial.stop(issue)
        result = "tracking_lost" if op.last_pair else "wait"
    else:
        result = op.follow(row, None if trial.phase == "EXPERT" else trial.recovery)
    if trial.control_changed():  # IK 期间可能已交还策略。重新核对控制权和来源时效，拒解也不能跳过这一步。
        return trial.skip("control_changed")
    if isinstance(result, str):
        return skip_expert_action(trial, result)
    if op.packet_issue(row):
        return skip_expert_action(trial, "tracking_lost")
    submit_expert_action(trial, row, *result)

def skip_expert_action(trial, reason):
    trial.skip(f"vr_{reason}")
    if reason in ("gap", "invalid"):
        trial.mark_gap()
    if reason == "tracking_lost" or (reason != "wait" and not trial.teleoperator.can_wait(trial.targets)):
        trial.begin_hold("EXPERT_PAUSED")

def submit_expert_action(trial, row, target, initial):
    op, anchoring = trial.teleoperator, trial.phase == "TAKEOVER_PENDING"
    if anchoring and initial is None:
        return trial.skip("vr_wait")
    trial.check_motion()
    trial.robot.require_feedback(row)
    if trial.recording_camera_issue():
        return
    if (expires := op.deadline(trial.targets, row)) is None:
        trial.skip("target_expiring")
        return trial.begin_hold("EXPERT_PAUSED")
    pose = target.wrist.filtered
    request = ActionRequest("teleop" if trial.demo else "expert", np.concatenate((pose.p, pose.q)), target.anchor_mode)
    submission = trial.submit_target(target.command, expires, request, origin=row, state=initial)
    if submission is None:
        trial.mark_gap()
        if not op.can_wait(trial.targets):
            trial.begin_hold("EXPERT_PAUSED")
        return
    op.commit(submission, target)
    if trial.demo and not trial.expert_submissions:
        trial.session.audio.submit(play_wav, "遥操作启动.wav")
    trial.expert_submissions += 1
    if anchoring and not trial.reason:
        trial.event("vr_anchored")
        trial.set_phase("EXPERT")

def observe_return(rollout, row=None):  # 首次停稳后才允许预测，交还首步还要用求解后复核的实测。
    if (state := rollout.recovery.observe(row)) is not None and row is not None:
        rollout.set_phase("RETURNING")
    elif state is None and rollout.phase == "RETURNING":
        rollout.begin_hold("RETURN_PENDING")
    return state
