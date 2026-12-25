import time
from dexmani_real.actions import ActionRequest, correct_model_step, decode_action
from dexmani_real.experiments.rollout import dagger
from dexmani_real.geometry.pose import DegenerateRotationError
from dexmani_real.kinematics import IKTargetRejected
from dexmani_real.kinematics.robot_model import PositionLimitError
from dexmani_real.observations.snapshot import source_issue
from dexmani_real.robots import commands
from dexmani_real.utils import SERVICE_POLL_S, reject_if

def run_policy_tick(t, skipped):
    row = policy_observation(t, skipped)
    if row is None:
        return
    selected = select_policy_action(t, row)
    if selected is None:
        return
    submit_by = t.tick_deadline(selected.prediction_by_ns)
    if not t.robot.hand.submission_fits(submit_by):
        return t.skip("insufficient_budget")
    try:
        command, step = decode_action(selected.action, t.robot, t.session.solver, row.arm["qpos"], t.ik_reference)
        submission = send_policy_action(t, row, command, selected, submit_by)
    except (DegenerateRotationError, IKTargetRejected, PositionLimitError) as exc:
        return t.stop(str(exc))
    if submission is not None:
        t.clock.commit(selected)
        t.waiting_since_ns = None
        t.policy_submissions += 1
        t.set_phase("RUNNING")
        if step is not None:
            t.ik_reference = step.commit(submission)

def service_policy(t, phase):
    if not t.service_control(0) or t.phase != phase:
        return False
    check_tracking(t)
    return True

def policy_observation(t, skipped):
    scheduler, phase = t.clock, t.phase
    if t.waiting_since_ns is None and phase != "RETURN_PENDING":
        t.waiting_since_ns = time.monotonic_ns()
    if phase == "RUNNING" and t.targets.last and skipped * scheduler.dt_ns >= scheduler.max_age_ns:
        return t.stop("prediction_expired")
    if "camera" not in t.inputs.spec.streams and not t.check_recording_camera():
        return
    discard = t.model.request is not None and t.model.request is not scheduler.pending  # 接管前的推理可结束，结果作废。
    deadline = t.tick_deadline() - scheduler.submission_budget_ns

    row = t.inputs.get_observation(t.channels, t.robot, t.streams, tick=t.tick, payload=not discard, deadline_ns=deadline,
                                   service=lambda: service_policy(t, phase))
    if t.reason or t.phase != phase:
        return t.skip("control_changed")
    if not check_inputs(t, row):
        return
    if discard:
        return t.skip("discard_pending")
    collect_prediction(t)
    if phase in dagger.RETURN_PHASES and dagger.observe_return(t, row) is None:
        return t.skip("return_pending")
    t.history.append(row)
    t.check_motion()
    return None if t.should_end() else row

def select_policy_action(t, row):
    scheduler, phase = t.clock, t.phase
    decision = scheduler.select(time.monotonic_ns(), source_ns=row.aligned.source_ns)
    if request := decision.request:
        t.model.predict(t.inputs, tuple(t.history), request)
    pending = scheduler.pending
    if scheduler.mode == "sync" and pending and not decision.window_end:

        def wait_sync():
            return (service_policy(t, phase) and scheduler.pending is pending
                    and t.robot.hand.submission_fits(t.tick_deadline(pending.first_by_ns)))

        if collect_prediction(t, wait_sync) is pending:
            decision = scheduler.select_ready(time.monotonic_ns())
    if t.reason or t.phase in dagger.HUMAN_PHASES:
        return
    if decision.window_end:
        return t.stop(decision.window_end)
    if decision.selected is None:
        return t.skip("prediction_pending")
    return decision.selected

def send_policy_action(t, row, command, selected, submit_by):
    robot, scheduler = t.robot, t.clock
    latest = submit_by - scheduler.submission_budget_ns
    due = robot.earliest_submission_ns(command)  # 推理可能压缩相邻指令的实际间隔。只在本拍内等待，不追发。
    while (now := time.monotonic_ns()) < due < latest:
        if not t.service_control(min(SERVICE_POLL_S, (due - now) / 1e9)) or selected.request is not scheduler.current:
            return None
        check_tracking(t)
    initial = None
    if t.phase == "RETURNING" and (initial := dagger.observe_return(t)) is None:
        return None
    if t.targets.last_joint_submission is None:
        initial = initial or robot.read_state()
        initial.require_feedback(t.runtime.arm, t.runtime.hand)
        arm, hand = initial.arm["qpos"], initial.hand["qpos"]
        command = correct_model_step(command.arm_qpos, command.hand_qpos, robot, arm, hand, joint=t.session.solver is None)
    req = selected.request
    if t.control_changed() or t.should_end() or req is not scheduler.current:
        return None
    t.check_motion()
    if not check_inputs(t, row):
        return None
    now = time.monotonic_ns()
    if end := scheduler.update_window(now, handoff=False):
        return t.stop(end)
    if max(now, due) >= latest:
        return t.skip("insufficient_budget")
    request = ActionRequest("policy", selected.action, request_slot=req.slot, action_index=selected.action_index)
    expiry = min(now + commands.COMMAND_LEASE_NS, selected.arm_expires_ns)
    return t.submit_target(command, expiry, request, submit_by_ns=submit_by, origin=row, state=initial)

def collect_prediction(trial, service=None, *, closing=False):
    model = trial.model
    request = model.request
    if request and service is None:
        check_stall(trial)
    try:
        actions = model.collect(service)
    except Exception as exc:
        if request is None or request is not trial.discarded_request or model.request is not None:
            raise
        trial.session.errors.append(("discarded_prediction", exc))  # 接管已作废这次预测。停用出错的策略，保留已确认的人工纠正。
        trial.motion.request_quit()
        trial.stop("discarded_prediction_failed", reason="quit")
        return None
    if closing and model.request is not None and model.request is not trial.discarded_request:
        raise TimeoutError("prediction unfinished at shutdown")
    if request and actions is not None and not trial.reason:
        return trial.clock.resolve(request, actions)
    return None

def check_inputs(trial, row) -> bool:
    row.require_feedback(trial.runtime.arm, trial.runtime.hand)
    check_tracking(trial)
    check_stall(trial)
    if issue := row.alignment_issue():
        trial.skip(issue)
        if trial.phase == "RETURN_PENDING" and issue == "hoi_before_segment":  # 只等有效的跟踪追上新段，禁用上一段点云。
            return False
        raise commands.FeedbackUnavailable(f"model_input_{issue}")
    return True

def check_tracking(trial):
    if trial.inputs.spec.hoi:
        issue = source_issue("hoi", trial.channels.read_cloud(), trial.runtime.execution.hoi_max_age_s)
        reject_if(issue, "hoi_unavailable", commands.FeedbackUnavailable)

def check_stall(trial):  # 控制权切换只作废结果，无法取消在途推理。超时必须停止这一轮并退出会话。
    if trial.reason:
        return
    now, model = time.monotonic_ns(), trial.model
    start, waiting = model.prediction_started_ns, trial.waiting_since_ns
    if start is not None and (model.prediction_finished_ns or now) - start >= trial.stall_ns:
        raise TimeoutError("prediction_timeout")
    reject_if(waiting is not None and now - waiting >= trial.stall_ns, "policy_no_progress", TimeoutError)
