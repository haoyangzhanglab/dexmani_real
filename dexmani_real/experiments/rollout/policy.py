"""策略窗口选择、交接和提交。人工接管期间只回收在途任务。"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from dexmani_real.actions import ActionRejected, ActionRequest, correct_model_step, decode_action
from dexmani_real.experiments.rollout import dagger
from dexmani_real.geometry.pose import DegenerateRotationError
from dexmani_real.kinematics.robot_model import PositionLimitError
from dexmani_real.observations import snapshot as obs
from dexmani_real.policies.action_chunking import PredictionRequest, SelectedAction, WindowEnd
from dexmani_real.robots import commands
from dexmani_real.utils.log import error_detail
from dexmani_real.utils.timing import INITIAL_STATE_TIMEOUT_S, SERVICE_POLL_S

if TYPE_CHECKING:
    from dexmani_real.experiments.episode import Trial

logger = logging.getLogger(__name__)


def run_policy_tick(trial: Trial, skipped: int) -> None:
    if trial.waiting_since_ns is None and trial.phase != "RETURN_PENDING" and trial.input_issue is None:
        trial.waiting_since_ns = time.monotonic_ns()
    elapsed_ns = skipped * trial.scheduler.dt_ns
    if trial.phase == "RUNNING" and trial.targets.last is not None and elapsed_ns >= trial.scheduler.max_age_ns:
        finish_window(trial, "prediction_expired")
        return
    row = get_observation(trial)
    if row is None:
        return
    try:
        selected = select_action(trial, row)
        if selected is None:
            return
        command, step = decode_action(
            selected.action,
            trial.robot,
            solver=trial.session.solver,
            measured=row.arm["qpos"][0],
            reference=trial.ik_reference,
        )
        submission = send_policy_action(trial, row, command, selected)
    except (DegenerateRotationError, ActionRejected) as exc:
        trial.stop(f"action_rejected: {exc}")
        return
    except (PositionLimitError, commands.HandCommandUnconfirmed) as exc:
        trial.stop(str(exc))
        return

    # 预算不足、交接或反馈中断都可能在解码后取消提交。此时不能消耗预测或更新 IK。
    if submission is None:
        return
    trial.waiting_since_ns = None
    trial.result.policy_submissions += 1
    trial.scheduler.commit(selected)
    trial.set_phase("RUNNING")
    if step is not None:
        trial.ik_reference = step.commit(submission)


def get_observation(trial: Trial) -> obs.Observation | None:
    """异步投影期间仍可停止或接管，过期的观测不能进入下一次预测。"""
    request = trial.model.request
    waiting = None
    if trial.phase != "RUNNING" and trial.hand_hold_ns is None:
        waiting = "hand_hold_pending"
    elif request is not None and request is not trial.scheduler.pending:
        waiting = "discard_pending"
    if "camera" not in trial.inputs.spec.streams and (issue := trial.recording_camera_issue()):
        trial.truncate_recording(issue)
        return None
    phase = trial.phase
    row = trial.inputs.get_observation(
        trial.channels,
        trial.robot,
        trial.streams,
        tick=trial.tick,
        payload=waiting is None,
        deadline_ns=trial.tick_deadline() - trial.scheduler.submission_budget_ns,
        service=lambda: trial._service_control(0) and trial.phase == phase and not pause_if_interrupted(trial),
    )
    if trial.finished or trial.phase != phase or row.missing == "scene_interrupted":
        trial.skip(row.missing or "control_changed")
        return None
    if not _model_input_valid(trial, row) or stalled(trial) or trial.phase != phase:
        return None
    if waiting:
        trial.skip(waiting)
        return None
    # 点云计算期间到达的异步预测仍可交接到本拍。
    collect_prediction(trial)
    if trial.finished or trial.phase != phase:
        return None
    if trial.phase in dagger.RETURN_PHASES and dagger.observe_return(trial, row) is None:
        trial.skip("return_pending")
        return None
    return row


def select_action(trial: Trial, row: obs.Observation) -> SelectedAction | None:
    trial.history.append(row)
    trial.check_motion()
    if trial.duration_expired():
        return None
    scheduler = trial.scheduler
    assert row.aligned is not None
    decision = scheduler.select(time.monotonic_ns(), source_ns=row.aligned.source_ns)
    if request := decision.request:
        trial.model.predict(trial.inputs, tuple(trial.history), request)
    # 拍内等待可能转交控制权。只接纳仍属当前请求的结果。
    pending = scheduler.pending
    wait_sync = scheduler.mode == "sync" and decision.window_end is None
    if wait_sync and pending is not None and collect_prediction(trial, lambda: _service_sync_wait(trial)) is pending:
        decision = scheduler.select_ready(time.monotonic_ns())
    if trial.finished or trial.phase in dagger.HUMAN_PHASES:
        return None
    if decision.window_end is not None:
        finish_window(trial, decision.window_end)
        return None
    selected = decision.selected
    if selected is None:
        trial.skip("prediction_pending")
        return None
    # 本拍已无联合提交余量时跳过解码和 IK。
    if not trial.robot.hand.submission_fits(trial.tick_deadline(selected.prediction_by_ns)):
        trial.skip("insufficient_budget")
        return None
    return selected


def send_policy_action(trial: Trial, row, command, selected):
    submit_by = trial.tick_deadline(selected.prediction_by_ns)
    latest = submit_by - trial.scheduler.submission_budget_ns
    # 推理延迟可能压缩下一步的实际间隔。只等待本拍内可满足的最短时间，禁止追发。
    due = trial.robot.earliest_submission_ns(command)
    while (now := time.monotonic_ns()) < due < latest:
        if not _service_policy_wait(trial, timeout=min(SERVICE_POLL_S, (due - now) / 1e9)):
            return None
    initial = None
    if trial.phase == "RETURNING" and (initial := dagger.observe_return(trial)) is None:
        return None
    if trial.control_changed():
        return None
    trial.check_motion()
    if trial.duration_expired() or not _model_input_valid(trial, row, before_submission=True):
        return None
    now = time.monotonic_ns()
    if end := trial.scheduler.window_end(now):
        finish_window(trial, end)
        return None
    if max(now, due) >= latest:
        trial.skip("insufficient_budget")
        return None

    # 首步或保持后恢复没有连续提交可参考，限速从新鲜实测起算。
    if trial.targets.last_joint_submission is None:
        if initial is None:
            initial = trial.robot.read_state()
        initial.require_feedback(trial.runtime.arm, trial.runtime.hand)
        assert initial.hand is not None
        command = correct_model_step(
            command.arm_qpos,
            command.hand_qpos,
            trial.robot,
            initial.arm["qpos"][0],
            initial.hand["qpos"][0],
            joint=trial.session.solver is None,
        )
        if (
            trial.control_changed()
            or trial.duration_expired()
            or not _model_input_valid(trial, row, before_submission=True)
        ):
            return None
    if (
        stalled(trial)
        or trial.phase in dagger.HUMAN_PHASES
        or selected.request.generation != trial.scheduler.generation
    ):
        return None
    try:
        return trial.submit_target(
            command,
            request=ActionRequest(
                "policy", selected.action, request_slot=selected.request.slot, action_index=selected.action_index
            ),
            stream_from=row,
            arm_expires_ns=min(now + commands.COMMAND_LEASE_NS, selected.arm_expires_ns),
            submit_by_ns=submit_by,
            initial_state=initial,
        )
    except commands.HandFeedbackGap:
        trial.skip("hand_feedback")
        trial.begin_hold()
        return None


def collect_prediction(trial: Trial, service=None) -> PredictionRequest | None:
    """回收已完成的任务，只有当前调度器接纳的预测才返回请求。"""
    request = trial.model.request
    if service is None and request is not None:
        # 非阻塞回收只取已观察到结束的任务，防止跨过上一轮检查后才超时。
        if trial.model.prediction_finished_ns is None:
            return None
        stalled(trial)
    try:
        actions = trial.model.collect(service)
    except Exception as exc:
        # 只隔离接管时明确作废的任务。服务回调异常时任务仍在途。
        if request is None or request is not trial.interrupted_request or not trial.model.idle:
            raise
        trial.result.discarded_prediction_error = error_detail("discarded_prediction", exc)
        logger.exception("已作废的推理失败，人工纠正仍有效。策略已停用，按 S 保存并退出。")
        if not trial.finished:
            trial.event("discarded_prediction_error")
            if trial.phase in dagger.RETURN_PHASES:
                trial.begin_hold("EXPERT_PAUSED")
        return None
    if request is None or actions is None:
        return None
    trial.interrupted_request = None
    if trial.result.prediction_stall is not None:
        return None
    accepted = trial.scheduler.resolve(request, actions)
    return None if trial.finished else accepted


def finish_window(trial: Trial, skip_reason: WindowEnd | None = None) -> None:
    if skip_reason is not None:
        trial.skip(skip_reason)
    collect_prediction(trial)
    if trial.finished or trial.target_expired():
        return
    if skip_reason == "handoff_missed" and trial.scheduler.adopt_at_time(time.monotonic_ns()):
        return
    trial.begin_hold()


def _model_input_valid(trial: Trial, row, *, before_submission: bool = False) -> bool:
    """设备过期立即停止。模型输入暂缺时制动，恢复后只允许新预测。"""
    row.require_feedback(trial.runtime.arm, trial.runtime.hand)
    if issue := row.alignment_issue():
        trial.skip(issue)
        _wait_input(trial, issue)
        return False
    if pause_if_interrupted(trial, check_tracking=before_submission):
        trial.skip(trial.input_issue or "hand_feedback")
        return False
    if trial.input_issue is not None:
        if input_expired(trial):
            return False
        trial.event("input_recovered")
        trial.input_issue = None
    return True


def _wait_input(trial: Trial, issue: str) -> None:
    if trial.input_issue is None:
        trial.mark_gap()
        trial.input_deadline_ns = time.monotonic_ns() + int(INITIAL_STATE_TIMEOUT_S * 1e9)
    if issue != trial.input_issue:
        trial.event(issue)
        trial.input_issue = issue
    trial.begin_hold()


def input_expired(trial: Trial) -> bool:
    if trial.input_issue is not None and time.monotonic_ns() >= trial.input_deadline_ns:
        trial.stop(f"model_input_timeout: {trial.input_issue}")
        return True
    return False


def pause_if_interrupted(trial: Trial, *, check_tracking: bool = True) -> bool:
    """首条预测也不能跨过反馈中断。提交前和拍间还要复查最新的物体跟踪。"""
    since = trial.clock.started_ns if trial.targets.last is None else trial.hand_hold_ns
    if trial.hand_interrupted(since):
        trial.begin_hold()
        return True
    if check_tracking and trial.inputs.tracking_unavailable(trial.channels):
        _wait_input(trial, "hoi_unavailable")
        return True
    return False


def _service_policy_wait(trial: Trial, *, timeout: float = 0) -> bool:
    """拍内等待时仍处理停止、接管和设备异常，控制权变化即放弃原动作。"""
    return trial._service_control(timeout) and trial.scheduler.active and not pause_if_interrupted(trial)


def _service_sync_wait(trial: Trial) -> bool:
    if not _service_policy_wait(trial):
        return False
    pending = trial.scheduler.pending
    assert pending is not None
    deadline = trial.tick_deadline(pending.first_by_ns)
    return trial.robot.hand.submission_fits(deadline)


def stalled(trial: Trial) -> bool:
    """清空调度器不会取消线程。人工控制不消耗策略等待预算，在途计算仍有截止。"""
    if trial.finished or trial.result.prediction_stall is not None:
        return trial.finished
    now = time.monotonic_ns()
    started = trial.model.prediction_started_ns
    finished = trial.model.prediction_finished_ns
    if started is not None and (finished or now) - started >= trial.stall_ns:
        reason = "prediction_timeout"
    elif (
        trial.input_issue is None
        and trial.waiting_since_ns is not None
        and now - trial.waiting_since_ns >= trial.stall_ns
    ):
        reason = "policy_no_progress"
    else:
        return False
    trial.result.prediction_stall = {
        "reason": reason,
        "timestamp_ns": now,
        "prediction_started_ns": started,
        "prediction_finished_ns": finished,
        "waiting_since_ns": trial.waiting_since_ns,
    }
    trial.interrupted_request = trial.model.request
    trial.event(reason)
    if trial.phase in (*dagger.HUMAN_PHASES, *dagger.RETURN_PHASES):
        logger.error("策略已停用，人工纠正仍可保存。%s", reason)
        if trial.phase in dagger.RETURN_PHASES:
            trial.begin_hold("EXPERT_PAUSED")
        return False
    trial.stop(reason, reason="failed")
    return True
