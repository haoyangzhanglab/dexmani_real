import time
from collections.abc import Sequence
from typing import Literal
import numpy as np
from dexmani_real.actions import ActionRequest
from dexmani_real.observations import snapshot as obs
from dexmani_real.ui.audio import play_wav

Owner = Literal["POLICY", "EXPERT"]
ControlPhase = Literal["HOLD", "POLICY", "EXPERT"]

def handle_intervention(trial, signals: Sequence[str]) -> None:
    if not trial.teleoperator or trial.reason:
        return
    if "space" in signals and trial.desired == "EXPERT":
        trial.begin_hold(None, event="clutch")
    elif ("v" in signals and trial.clock.started_ns is not None and not trial.motion.stop_signal.is_set()
          and (not trial.demo or trial.desired is None)):
        trial.begin_hold("POLICY" if trial.desired == "EXPERT" else "EXPERT", event="vr_operator_v")

def run_expert_tick(trial) -> None:
    op = trial.teleoperator
    row = obs.read_vr_observation(trial.streams, trial.robot, tick=trial.tick)
    trial.robot.require_feedback(row)
    if issue := op.packet_issue(row):
        if trial.demo and trial.phase == "EXPERT":
            return trial.stop(issue)
        result = "expired" if op.last_pair else "wait"
    else:
        result = op.follow(row, trial.recovery)
    if trial.control_changed():
        return trial.skip("control_changed")
    if isinstance(result, str):
        trial.skip(f"vr_{result}")
        lost = result in ("expired", "wrist_jump", "hand_rejected", "ik_rejected")
        if lost or (result != "wait" and not op.can_wait(trial.targets)):
            trial.begin_hold(None, event="tracking_lost")
        return
    if op.packet_issue(row):
        trial.skip("vr_expired")
        return trial.begin_hold(None, event="tracking_lost")
    submit_expert_action(trial, row, *result)

def submit_expert_action(trial, row, target, initial):
    op = trial.teleoperator
    if trial.phase == "HOLD" and initial is None:
        return trial.skip("vr_wait")
    trial.check_motion()
    trial.robot.require_feedback(row)
    if (expires := op.deadline(trial.targets, row)) is None:
        trial.skip("target_expiring")
        return trial.begin_hold(None, event="tracking_lost")
    pose = target.wrist.filtered
    request = ActionRequest("teleop" if trial.demo else "expert", np.concatenate((pose.p, pose.q)), target.anchor_mode)
    submission = trial.submit_target(target.command, expires, request, origin=row, state=initial)
    if submission is None:
        if not op.can_wait(trial.targets):
            trial.begin_hold(None, event="tracking_lost")
        return
    op.commit(submission, target)
    trial.activate("EXPERT")
    if trial.demo and not trial.expert_submissions:
        trial.session.audio.submit(play_wav, "遥操作启动.wav")
    trial.expert_submissions += 1

def observe_return(trial, row=None):
    """停稳后才能预测。求解期间若移动，丢弃窗口，保留原来的超时起点。"""
    state = trial.recovery.observe(row)
    if state is None and trial.clock.history:
        trial.clock.invalidate()
        trial.ik_reference = None
    elif state is not None and row is not None and trial.waiting_since_ns is None:
        trial.waiting_since_ns = time.monotonic_ns()
    return state
