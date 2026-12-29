import numpy as np
from dexmani_real.actions import ActionRequest
from dexmani_real.observations import snapshot as obs
from dexmani_real.ui.audio import play_wav

def run_expert_tick(trial) -> None:
    teleop = trial.teleoperator
    observation = obs.read_vr_observation(trial.streams, trial.robot, tick=trial.tick)
    trial.robot.require_feedback(observation)
    if issue := teleop.packet_issue(observation):
        if trial.demo and trial.phase == "EXPERT":
            return trial.stop(issue)
        result = "expired" if teleop.last_pair else "wait"
    else:
        result = teleop.follow(observation, trial.recovery)

    if trial.control_changed():
        return trial.skip("control_changed")

    if isinstance(result, str):
        trial.skip(f"vr_{result}")
        lost = result in ("expired", "wrist_jump", "hand_rejected", "ik_rejected")
        if lost or (result != "wait" and not teleop.can_wait(trial.targets)):
            trial.begin_hold(None, event="tracking_lost")
        return

    # 重定向和 IK 期间，原始 VR 帧可能已经过期。
    if teleop.packet_issue(observation):
        trial.skip("vr_expired")
        return trial.begin_hold(None, event="tracking_lost")

    target, initial = result
    if trial.phase == "HOLD" and initial is None:
        return trial.skip("vr_wait")

    trial.check_motion()
    trial.robot.require_feedback(observation)
    expires_ns = teleop.deadline(trial.targets, observation)
    if expires_ns is None:
        trial.skip("target_expiring")
        return trial.begin_hold(None, event="tracking_lost")

    pose = target.wrist.filtered
    request = ActionRequest(
        "teleop" if trial.demo else "expert",
        np.concatenate((pose.p, pose.q)),
        target.anchor_mode,
    )
    submission = trial.submit_target(
        target.command, expires_ns, request,
        submit_by_ns=trial.tick_deadline(),
        origin=observation,
        state=initial,
    )
    if submission is None:
        if not teleop.can_wait(trial.targets):
            trial.begin_hold(None, event="tracking_lost")
        return

    teleop.commit(submission, target)
    trial.activate("EXPERT")
    if trial.play_start_sound:
        trial.session.audio.submit(play_wav, "遥操作启动.wav")
        trial.play_start_sound = False
