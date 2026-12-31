import numpy as np
from dexmani_real.actions import ActionRequest
from dexmani_real.observations import snapshot as obs
from dexmani_real.teleop.tracking import TeleopAction, TeleopStart
from dexmani_real.ui.audio import play_wav

def run_expert_tick(trial) -> None:
    teleop = trial.teleoperator
    observation = obs.read_vr_observation(trial.streams, trial.robot, tick=trial.tick)
    trial.robot.require_feedback(observation)

    if issue := teleop.packet_issue(observation):
        if trial.demo and trial.phase == "EXPERT":
            return trial.stop(issue)
        proposal = "expired" if teleop.last_pair else "wait"
    else:
        proposal = teleop.follow(observation, trial.recovery, trial.ik_reference)

    # 重定向和 IK 期间可能切换控制权，旧目标和拒解结果都要丢弃。
    if trial.control_changed():
        return trial.skip("control_changed")

    if isinstance(proposal, str):
        trial.skip(f"vr_{proposal}")
        tracking_lost = proposal in ("expired", "wrist_jump", "hand_rejected", "ik_rejected")
        if tracking_lost or (proposal != "wait" and not teleop.can_wait(trial.targets)):
            trial.begin_hold(None, event="tracking_lost")
        return

    # 求解耗时也计入原始 VR 帧的有效期。
    if teleop.packet_issue(observation):
        trial.skip("vr_expired")
        return trial.begin_hold(None, event="tracking_lost")

    trial.check_motion()
    arm_expires_ns = teleop.deadline(trial.targets, observation)
    if arm_expires_ns is None:
        trial.skip("target_expiring")
        return trial.begin_hold(None, event="tracking_lost")

    return _submit_expert_target(trial, observation, proposal, arm_expires_ns)

def _submit_expert_target(
    trial,
    observation: obs.Observation,
    proposal: TeleopStart | TeleopAction,
    arm_expires_ns: int,
) -> None:
    teleop = trial.teleoperator

    # 首拍用提交前的同一份实测建锚、限速和记录。
    if isinstance(proposal, TeleopStart):
        recovery = trial.recovery
        origin = recovery.observe() if recovery else trial.robot.require_feedback()
        if origin is None:
            recovery.reset()
            return trial.skip("vr_wait")
        start_state = origin
        target = teleop.start(proposal, origin)
    else:
        origin = trial.robot.require_feedback(observation)
        start_state = None
        target = proposal

    obs.record_control_state(origin, trial.tick)
    wrist_goal = target.wrist.filtered
    request = ActionRequest(
        "teleop" if trial.demo else "expert",
        np.concatenate((wrist_goal.p, wrist_goal.q)),
        target.anchor_mode,
    )
    submission = trial.submit_target(
        target.command, arm_expires_ns, request,
        submit_by_ns=trial.tick_deadline(),
        ik_step=target.ik_step,
        origin=origin,
        state=start_state,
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
