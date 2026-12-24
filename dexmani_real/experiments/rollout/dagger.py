"""DAgger 人工接管、离合和交还。控制权与录制始终属于同一轮 rollout。"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from dexmani_real.experiments.vr_control import skip_vr_frame, submit_vr_target
from dexmani_real.observations import snapshot as obs

if TYPE_CHECKING:
    from dexmani_real.experiments.rollout.policy import PolicyRollout
    from dexmani_real.robots.state import RobotState
    from dexmani_real.teleoperators.vr.tracking import VRFollower, VRWait

logger = logging.getLogger(__name__)

ControlPhase = Literal[
    "RUNNING", "RESUMING", "TAKEOVER_PENDING", "EXPERT", "EXPERT_PAUSED", "RETURN_PENDING", "RETURNING"
]
HUMAN_PHASES = ("TAKEOVER_PENDING", "EXPERT", "EXPERT_PAUSED")
RETURN_PHASES = ("RETURN_PENDING", "RETURNING")


def handle_intervention(rollout: PolicyRollout, signals: Sequence[str]) -> None:
    """人工移手优先于交还请求，暂停期间须再次按 V。"""
    if "space" in signals and rollout.phase in HUMAN_PHASES:
        if rollout.phase != "EXPERT_PAUSED" and not rollout.finished:
            rollout.begin_hold("EXPERT_PAUSED")
        return
    if "v" not in signals or rollout.vr is None or rollout.finished or rollout.scheduler.started_ns is None:
        return
    if rollout.motion.stop_signal.is_set() or rollout.duration_expired():
        return
    rollout.event("vr_operator_v")
    if rollout.phase not in HUMAN_PHASES or rollout.phase == "EXPERT_PAUSED":
        rollout.interrupted_request = rollout.model.request
        rollout.waiting_since_ns = None
        rollout.input_issue = None
        rollout.recovery.requested_ns = time.monotonic_ns()
        rollout.vr.begin()
        rollout.begin_hold("TAKEOVER_PENDING")
    elif rollout.result.discarded_prediction_error or rollout.result.prediction_stall:
        logger.warning("策略已停用，按 S 保存并退出。")
        rollout.begin_hold("EXPERT_PAUSED")
    else:
        rollout.begin_hold("RETURN_PENDING")
        logger.info("交还策略，保持至首条新预测提交。")


def run_expert_tick(rollout: PolicyRollout, *, due: bool) -> None:
    """接管时先等待新的稳定锚点，已开始的跟踪在制动期间仍须监测腕姿跳变。"""
    vr = rollout.vr
    assert vr is not None
    row = _expert_observation(rollout, vr, due=due)
    if row is None:
        return
    active = rollout.phase == "EXPERT"
    decision = vr.source_issue(row) or vr.follow(row, None if active else rollout.recovery)
    # 求解期间可能已经按键交还，连拒解后的保持也要服从新的控制权。
    if rollout.control_changed() or rollout.duration_expired():
        rollout.skip("control_changed")
        return
    if isinstance(decision, str):
        _handle_expert_wait(rollout, decision)
        return
    target, initial = decision
    if target.command is None:
        # 接管候选被拒绝时绝不能重发策略目标，也不能把它记成专家标签。
        logger.warning("VR 目标被拒绝，重新锚定：%s", target.reason)
        rollout.skip("vr_solver_rejected")
        rollout.event("vr_reanchor")
        rollout.begin_hold("TAKEOVER_PENDING")
        return
    if not active and initial is None:
        rollout.skip("vr_wait")
        return

    # 求解可能耗尽本拍预算。再次核对来源和反馈，完整提交后才能更新跟踪参考。
    rollout.check_motion()
    rollout.check_recording()
    if issue := vr.source_issue(row):
        _handle_expert_wait(rollout, issue)
        return
    if rollout.hand_interrupted(rollout.hand_hold_ns):
        rollout.skip("hand_feedback")
        rollout.begin_hold("TAKEOVER_PENDING")
        return
    if not _expert_sample_valid(rollout, row):
        return
    expires = rollout.teleoperator.deadline(rollout.targets, row.control_timestamp_ns, row.vr)
    submission = submit_vr_target(rollout, row, target, initial, source="expert", expires_ns=expires)
    if isinstance(submission, str):
        if submission != "wait":
            rollout.begin_hold("TAKEOVER_PENDING" if submission == "hand_feedback" else "EXPERT_PAUSED")
        return
    rollout.result.expert_submissions += 1
    rollout.teleoperator.commit(submission, target)
    if not rollout.finished and rollout.phase == "TAKEOVER_PENDING":
        rollout.event("vr_anchored")
        rollout.set_phase("EXPERT")
        logger.info("人工控制已接管。")


def _expert_observation(rollout: PolicyRollout, vr: VRFollower, *, due: bool) -> obs.Observation | None:
    """拍间只累计停稳。人工暂停仍记录传感器数据，不能生成动作。"""
    if rollout.phase == "EXPERT" and rollout.hand_interrupted(None):
        rollout.begin_hold("TAKEOVER_PENDING")
        if rollout.finished:
            return None
    if not due:
        if rollout.phase == "TAKEOVER_PENDING" and not rollout.robot.arm_hold_pending:
            rollout.recovery.observe()
        return None

    paused = rollout.phase == "EXPERT_PAUSED"
    sampling = rollout.phase == "EXPERT" or rollout.recovery.after_ns is not None
    if not paused and not vr.started and (not sampling or rollout.robot.arm_hold_pending):
        rollout.skip("takeover_pending")
        return None
    row = obs.read_vr_observation(rollout.channels, rollout.robot, tick=rollout.tick)
    if not _expert_sample_valid(rollout, row) or paused:
        rollout.skip("expert_paused" if paused else "takeover_pending")
        return None
    return row


def _expert_sample_valid(rollout: PolicyRollout, row: obs.Observation) -> bool:
    row.require_feedback(rollout.runtime.arm, rollout.runtime.hand)
    if rollout.session.record_rgbd and (
        issue := obs.camera_issue(row.camera, rollout.runtime.camera, now_ns=time.monotonic_ns())
    ):
        rollout.truncate_recording(issue)
        return False
    return True


def _handle_expert_wait(rollout: PolicyRollout, reason: VRWait) -> None:
    if skip_vr_frame(rollout, reason):
        return
    if reason == "invalid":
        rollout.event("vr_invalid")
        rollout.begin_hold("TAKEOVER_PENDING")
    else:
        rollout.begin_hold("EXPERT_PAUSED")


def observe_return(rollout: PolicyRollout, row=None) -> RobotState | None:
    """首次停稳后才允许预测，交还首步还要用求解后复核的实测。"""
    assert rollout.vr is not None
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
