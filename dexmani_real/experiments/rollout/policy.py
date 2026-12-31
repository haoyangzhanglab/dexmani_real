import time
from dexmani_real.actions import ActionRequest
from dexmani_real.geometry.pose import DegenerateRotationError
from dexmani_real.kinematics import IKTargetRejected
from dexmani_real.kinematics.robot_model import PositionLimitError
from dexmani_real.observations.snapshot import source_issue
from dexmani_real.policies.action_chunking import PredictionRequest, SelectedAction
from dexmani_real.policies.outputs import correct_model_step, decode_action
from dexmani_real.robots import commands
from dexmani_real.robots.errors import FeedbackUnavailable
from dexmani_real.utils import SERVICE_POLL_S, reject_if

def run_policy_tick(trial, skipped: int) -> None:
    scheduler = trial.scheduler
    generation = trial.generation

    if (
        trial.phase == "POLICY"
        and trial.targets.last
        and skipped * trial.clock.dt_ns >= scheduler.max_age_ns
    ):
        return trial.stop("prediction_expired")

    # 等待上一段推理时仍要核对观测时效，像素和点云可跳过。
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

    scheduler.history.append(observation.aligned)
    trial.check_motion()
    if not trial.should_end():
        execute_prediction(trial, observation)

def select_action(trial, source_ns: int, generation: int) -> SelectedAction | None:
    scheduler = trial.scheduler
    now_ns = time.monotonic_ns()
    selected = scheduler.select_ready(now_ns)

    if request := scheduler.prefetch(now_ns, source_ns):
        trial.model.predict(trial.inputs, tuple(scheduler.history), request)

    pending = scheduler.pending
    if scheduler.mode != "sync" or pending is None:
        return selected

    # 同步等待不能占用手部提交的时间预算。
    def can_wait() -> bool:
        return trial.service_control(generation=generation) and trial.robot.hand.submission_fits(
            trial.tick_deadline(pending.first_by_ns)
        )

    if collect_prediction(trial, can_wait) is pending:
        return scheduler.select_ready(time.monotonic_ns())
    return selected

def execute_prediction(trial, row) -> None:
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
            selected.action, trial.robot, trial.session.solver,
            measured=row.arm["qpos"],
            reference=trial.ik_reference,
            action_key=trial.inputs.info.action_key,
        )
        submission = send_policy_action(
            trial, row, command,
            ik_step=ik_step,
            selected=selected,
            submit_by=submit_by_ns,
        )
    except (DegenerateRotationError, IKTargetRejected, PositionLimitError) as exc:
        return trial.stop(str(exc))

    # 提交未完成时保留游标，异步模式仍按实际拍号选动作。
    if submission is not None:
        trial.scheduler.commit(selected)
        trial.activate("POLICY")

def send_policy_action(
    trial, row, command, ik_step,
    selected: SelectedAction,
    submit_by: int,
):
    """提交窗口同时受预测时效、相邻指令间隔和手部写入耗时约束。"""
    robot = trial.robot
    scheduler = trial.scheduler
    latest_ns = submit_by - scheduler.submission_budget_ns
    generation = trial.generation

    # 推理会压缩相邻指令的间隔，只在本拍内等待。
    earliest_ns = robot.earliest_submission_ns(command)
    while (now_ns := time.monotonic_ns()) < earliest_ns < latest_ns:
        wait_s = min(SERVICE_POLL_S, (earliest_ns - now_ns) / 1e9)
        if not trial.service_control(wait_s, generation=generation):
            return trial.skip("control_changed")

    if trial.control_changed() or selected.request is not scheduler.current:
        return trial.skip("control_changed")

    start_state = None
    if trial.phase == "HOLD":
        start_state = trial.observe_recovery()
        if start_state is None:
            return trial.skip("return_pending")

    # 不能跨 HOLD 沿用旧目标，首步限速以提交前的实测为准。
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
    if max(now_ns, earliest_ns) >= latest_ns:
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
        ik_step=ik_step,
        origin=row,
        state=start_state,
    )

def collect_prediction(trial, service=None) -> PredictionRequest | None:
    request = trial.model.request
    if request is None:
        return None

    actions = trial.model.collect(service)
    if actions is None:
        return None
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

def check_tracking(trial) -> None:
    if trial.hoi:
        issue = source_issue("hoi", trial.hoi.read_cloud(), trial.runtime.execution.hoi_max_age_s)
        reject_if(issue, "hoi_unavailable", FeedbackUnavailable)

def check_stall(trial) -> None:
    # 接管不会取消在途推理，推理耗时和策略停滞时间须分开计。
    now_ns = time.monotonic_ns()
    model = trial.model
    stall_ns = trial.scheduler.stall_ns
    inference_start_ns = model.prediction_started_ns
    wait_start_ns = trial.waiting_since_ns

    if inference_start_ns is not None:
        elapsed_ns = (model.prediction_finished_ns or now_ns) - inference_start_ns
        if elapsed_ns >= stall_ns:
            raise TimeoutError("prediction_timeout")

    reject_if(
        wait_start_ns is not None and now_ns - wait_start_ns >= stall_ns,
        "policy_no_progress",
        TimeoutError,
    )
