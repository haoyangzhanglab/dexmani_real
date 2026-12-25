import time
from dexmani_real.actions import ActionRequest, correct_model_step, decode_action
from dexmani_real.experiments.rollout import dagger
from dexmani_real.geometry.pose import DegenerateRotationError
from dexmani_real.kinematics import IKTargetRejected
from dexmani_real.kinematics.robot_model import PositionLimitError
from dexmani_real.observations.snapshot import source_issue
from dexmani_real.robots import commands
from dexmani_real.utils import SERVICE_POLL_S, reject_if

def run_policy_tick(trial, skipped):
    scheduler, phase = trial.clock, trial.phase
    if trial.waiting_since_ns is None and phase != "RETURN_PENDING":
        trial.waiting_since_ns = time.monotonic_ns()
    if phase == "RUNNING" and trial.targets.last and skipped * scheduler.dt_ns >= scheduler.max_age_ns:
        return trial.stop("prediction_expired")
    if "camera" not in trial.inputs.spec.streams and trial.recording_camera_issue():
        return
    discard = trial.model.request is not None and trial.model.request is not scheduler.pending  # 接管前的推理可结束，结果作废。
    deadline = trial.tick_deadline() - scheduler.submission_budget_ns

    row = trial.inputs.get_observation(trial.hoi, trial.robot, trial.streams, tick=trial.tick, payload=not discard,
                                       deadline_ns=deadline, service=lambda: trial.service_control(phase=phase))
    if trial.reason or trial.phase != phase:
        return trial.skip("control_changed")
    if not check_inputs(trial, row):
        return
    if discard:
        return trial.skip("discard_pending")
    collect_prediction(trial)
    if phase in dagger.RETURN_PHASES and dagger.observe_return(trial, row) is None:
        return trial.skip("return_pending")
    scheduler.history.append(row)
    trial.check_motion()
    if not trial.should_end():
        execute_prediction(trial, row)

def select_action(trial, source_ns, phase):
    scheduler, now = trial.clock, time.monotonic_ns()
    selected = scheduler.select_ready(now)
    if request := scheduler.prefetch(now, source_ns, selected):
        trial.model.predict(trial.inputs, tuple(scheduler.history), request)
    pending = scheduler.pending
    if scheduler.mode != "sync" or pending is None:
        return selected

    def wait_sync():
        return (trial.service_control(phase=phase) and scheduler.pending is pending
                and trial.robot.hand.submission_fits(trial.tick_deadline(pending.first_by_ns)))

    if collect_prediction(trial, wait_sync) is pending:
        return scheduler.select_ready(time.monotonic_ns())
    return selected

def execute_prediction(trial, row):
    phase = trial.phase
    selected = select_action(trial, row.aligned.source_ns, phase)
    if trial.reason or trial.phase != phase:
        return
    if selected is None:
        return trial.skip("prediction_pending")
    submit_by = trial.tick_deadline(selected.prediction_by_ns)
    if not trial.robot.hand.submission_fits(submit_by):
        return trial.skip("insufficient_budget")
    try:
        command, step = decode_action(selected.action, trial.robot, trial.session.solver, row.arm["qpos"], trial.ik_reference)
        submission = send_policy_action(trial, row, command, selected, submit_by)
    except (DegenerateRotationError, IKTargetRejected, PositionLimitError) as exc:
        return trial.stop(str(exc))
    if submission is not None:
        trial.clock.commit(selected)
        trial.waiting_since_ns = None
        trial.policy_submissions += 1
        trial.set_phase("RUNNING")
        trial.ik_reference = step.commit(submission) if step is not None else None

def send_policy_action(trial, row, command, selected, submit_by):
    robot, scheduler = trial.robot, trial.clock
    latest = submit_by - scheduler.submission_budget_ns
    due = robot.earliest_submission_ns(command)  # 推理可能压缩相邻指令的实际间隔。只在本拍内等待，不追发。
    while (now := time.monotonic_ns()) < due < latest:
        if not trial.service_control(min(SERVICE_POLL_S, (due - now) / 1e9)) or selected.request is not scheduler.current:
            return None
        check_tracking(trial)
    initial = None
    if trial.phase == "RETURNING" and (initial := dagger.observe_return(trial)) is None:
        return None
    if trial.targets.last_joint_submission is None:
        initial = robot.require_feedback(initial)
        arm, hand = initial.arm["qpos"], initial.hand["qpos"]
        command = correct_model_step(command.arm_qpos, command.hand_qpos, robot, arm, hand, joint=trial.session.solver is None)
    req = selected.request
    if trial.control_changed() or req is not scheduler.current:
        return None
    trial.check_motion()
    if not check_inputs(trial, row):
        return None
    now = time.monotonic_ns()
    scheduler.update_window(now)
    if max(now, due) >= latest:
        return trial.skip("insufficient_budget")
    request = ActionRequest("policy", selected.action, request_slot=req.slot, action_index=selected.action_index)
    expiry = min(now + commands.COMMAND_LEASE_NS, selected.arm_expires_ns)
    return trial.submit_target(command, expiry, request, submit_by_ns=submit_by, origin=row, state=initial)

def collect_prediction(trial, service=None, *, closing=False):
    model, request = trial.model, trial.model.request
    try:
        actions = model.collect(service)
    except Exception as exc:
        if request is None or not model.discarded or model.request is not None:
            raise
        trial.session.errors.append(("discarded_prediction", exc))  # 接管已作废这次预测。停用出错的策略，保留已确认的人工纠正。
        trial.motion.request_quit()
        trial.stop("discarded_prediction_failed", reason="quit")
        return None
    reject_if(closing and model.request is not None and not model.discarded, "prediction unfinished at shutdown", TimeoutError)
    return trial.clock.resolve(request, actions) if request and actions is not None and not trial.reason else None

def check_inputs(trial, row) -> bool:
    trial.robot.require_feedback(row)
    check_tracking(trial)
    check_stall(trial)
    if issue := row.alignment_issue():
        trial.skip(issue)
        if trial.phase == "RETURN_PENDING" and issue == "hoi_before_segment":  # 只等有效的跟踪追上新段，禁用上一段点云。
            return False
        raise commands.FeedbackUnavailable(f"model_input_{issue}")
    return True

def check_tracking(trial):
    if trial.hoi:
        issue = source_issue("hoi", trial.hoi.read_cloud(), trial.runtime.execution.hoi_max_age_s)
        reject_if(issue, "hoi_unavailable", commands.FeedbackUnavailable)

def check_stall(trial):  # 控制权切换只作废结果，无法取消在途推理。超时必须停止这一轮并退出会话。
    now, model = time.monotonic_ns(), trial.model
    start, waiting = model.prediction_started_ns, trial.waiting_since_ns
    if start is not None and (model.prediction_finished_ns or now) - start >= trial.clock.stall_ns:
        raise TimeoutError("prediction_timeout")
    reject_if(waiting is not None and now - waiting >= trial.clock.stall_ns, "policy_no_progress", TimeoutError)
