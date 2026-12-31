import time
from dexmani_real.actions import ActionRequest
from dexmani_real.geometry.pose import DegenerateRotationError
from dexmani_real.kinematics import IKTargetRejected
from dexmani_real.kinematics.robot_model import PositionLimitError
from dexmani_real.observations.snapshot import source_issue
from dexmani_real.policies.outputs import correct_model_step, decode_action
from dexmani_real.robots import commands
from dexmani_real.robots.errors import FeedbackUnavailable
from dexmani_real.utils import SERVICE_POLL_S, reject_if

def run_policy_tick(trial, skipped):
    scheduler = trial.scheduler
    generation = trial.generation
    if (
        trial.phase == "POLICY"
        and trial.targets.last
        and skipped * trial.clock.dt_ns >= scheduler.max_age_ns
    ):
        return trial.stop("prediction_expired")

    # 等待旧推理结束时仍需检查观测时效，可省去模型输入的构造。
    request = trial.model.request
    discard_pending = request is not None and request is not scheduler.pending
    observe_by_ns = trial.tick_deadline() - scheduler.submission_budget_ns
    observation = trial.inputs.get_observation(
        trial.hoi, trial.robot, trial.streams,
        tick=trial.tick,
        payload=not discard_pending,
        deadline_ns=observe_by_ns,
        service=lambda: trial.service_control(generation=generation),
    )
    if trial.reason or trial.generation != generation:
        return trial.skip("control_changed")
    if not check_inputs(trial, observation):
        return
    if discard_pending:
        return trial.skip("discard_pending")

    collect_prediction(trial)
    if trial.phase == "HOLD" and trial.observe_recovery(observation) is None:
        return trial.skip("return_pending")

    # 交还时可能在 HOLD 开始积累历史，首条策略动作仍属于这段历史。
    if not scheduler.history:
        trial.event("policy_history_start")
    scheduler.history.append(observation.aligned)
    trial.check_motion()
    if not trial.should_end():
        execute_prediction(trial, observation)

def select_action(trial, source_ns, generation):
    scheduler = trial.scheduler
    now_ns = time.monotonic_ns()
    selected = scheduler.select_ready(now_ns)
    if request := scheduler.prefetch(now_ns, source_ns):
        trial.model.predict(trial.inputs, tuple(scheduler.history), request)

    pending = scheduler.pending
    if scheduler.mode != "sync" or pending is None:
        return selected

    def wait_sync():
        return trial.service_control(generation=generation) and trial.robot.hand.submission_fits(
            trial.tick_deadline(pending.first_by_ns)
        )

    if collect_prediction(trial, wait_sync) is pending:
        return scheduler.select_ready(time.monotonic_ns())
    return selected

def execute_prediction(trial, row):
    generation = trial.generation
    selected = select_action(trial, row.aligned.source_ns, generation)
    if trial.reason or trial.generation != generation:
        return trial.skip("control_changed")
    if selected is None:
        return trial.skip("prediction_pending")

    submit_by_ns = trial.tick_deadline(selected.prediction_by_ns)
    if not trial.robot.hand.submission_fits(submit_by_ns):
        return trial.skip("insufficient_budget")

    try:
        command, ik_step = decode_action(
            selected.action,
            trial.robot,
            trial.session.solver,
            measured=row.arm["qpos"],
            reference=trial.ik_reference,
            action_key=trial.inputs.info.action_key,
        )
        submission = send_policy_action(trial, row, command, selected, submit_by_ns)
    except (DegenerateRotationError, IKTargetRejected, PositionLimitError) as exc:
        return trial.stop(str(exc))

    # 只有完整提交后才能推进执行游标和 IK 参考。
    if submission is not None:
        trial.scheduler.commit(selected)
        trial.activate("POLICY")
        trial.ik_reference = ik_step.commit(submission) if ik_step is not None else None

def send_policy_action(trial, row, command, selected, submit_by):
    robot = trial.robot
    scheduler = trial.scheduler
    latest_start_ns = submit_by - scheduler.submission_budget_ns
    generation = trial.generation

    # 推理耗时会压缩相邻指令的间隔。只在本拍内等待，不追发。
    earliest_start_ns = robot.earliest_submission_ns(command)
    while (now_ns := time.monotonic_ns()) < earliest_start_ns < latest_start_ns:
        wait_s = min(SERVICE_POLL_S, (earliest_start_ns - now_ns) / 1e9)
        if not trial.service_control(wait_s, generation=generation):
            return trial.skip("control_changed")

    if trial.control_changed() or selected.request is not scheduler.current:
        return trial.skip("control_changed")

    start_state = None
    if trial.phase == "HOLD":
        start_state = trial.observe_recovery()
        if start_state is None:
            return trial.skip("return_pending")

    # 启动和交还后的首步以实测关节角为准，不能跨 HOLD 沿用旧目标。
    if trial.targets.last_joint_submission is None:
        start_state = robot.require_feedback(start_state)
        measured_arm = start_state.arm["qpos"]
        measured_hand = start_state.hand["qpos"]
        command = correct_model_step(
            command.arm_qpos, command.hand_qpos, robot,
            previous_arm=measured_arm,
            previous_hand=measured_hand,
            action_key=trial.inputs.info.action_key,
        )

    trial.check_motion()
    if not check_inputs(trial, row):
        return None

    now_ns = time.monotonic_ns()
    scheduler.update_window(now_ns)
    if max(now_ns, earliest_start_ns) >= latest_start_ns:
        return trial.skip("insufficient_budget")

    request = ActionRequest(
        "policy", selected.action,
        request_slot=selected.request.slot,
        action_index=selected.action_index,
    )
    arm_expires_ns = min(now_ns + commands.COMMAND_LEASE_NS, selected.arm_expires_ns)
    return trial.submit_target(
        command, arm_expires_ns, request,
        submit_by_ns=submit_by,
        origin=row,
        state=start_state,
    )

def collect_prediction(trial, service=None):
    request = trial.model.request
    if request is None:
        return None

    actions = trial.model.collect(service)
    if actions is not None:
        return trial.scheduler.resolve(request, actions)

def check_inputs(trial, row) -> bool:
    trial.robot.require_feedback(row)
    check_tracking(trial)
    check_stall(trial)

    if issue := row.alignment_issue():
        trial.skip(issue)
        # 切段后要等跟踪器追上新段，不能沿用旧点云。
        if trial.phase == "HOLD" and issue == "hoi_before_segment":
            return False
        raise FeedbackUnavailable(f"model_input_{issue}")
    return True

def check_tracking(trial):
    if trial.hoi:
        issue = source_issue("hoi", trial.hoi.read_cloud(), trial.runtime.execution.hoi_max_age_s)
        reject_if(issue, "hoi_unavailable", FeedbackUnavailable)

def check_stall(trial):
    # 交接不会取消在途推理，需分别判断推理超时和策略停滞。
    now_ns = time.monotonic_ns()
    model = trial.model
    stall_ns = trial.scheduler.stall_ns
    started_ns = model.prediction_started_ns
    waiting_since_ns = trial.waiting_since_ns

    if started_ns is not None and (model.prediction_finished_ns or now_ns) - started_ns >= stall_ns:
        raise TimeoutError("prediction_timeout")
    reject_if(
        waiting_since_ns is not None and now_ns - waiting_since_ns >= stall_ns,
        "policy_no_progress",
        TimeoutError,
    )
