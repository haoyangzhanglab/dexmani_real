"""用设备替身验证执行窗口、预测请求和跳帧录制。"""

from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.deployment.preflight import validate_execution_config
from dexmani_real.deployment.rollout import Rollout
from dexmani_real.deployment.scheduler import ActionChunk
from dexmani_real.robot.commands import (
    COMMAND_LEASE_NS,
    CommandExpired,
    OperationCancelled,
    RobotCommand,
)
from dexmani_real.runtime.observation import ObservationNeeds


@pytest.mark.parametrize("mode", ["sync", "async", "rtc"])
def test_execution_window_uses_prediction_length(mode):
    info = SimpleNamespace(
        supports_rtc=True, observation_fields=("joint_state",),
        n_action_steps=2, future_steps=4,
    )
    execution = ExecutionConfig(control_dt_s=.05, mode=mode)
    for steps in (1, 3, 4):
        validate_execution_config(info, replace(execution, action_steps=steps))
    for steps in (0, 5):
        with pytest.raises(ValueError, match="execution.action_steps"):
            validate_execution_config(info, replace(execution, action_steps=steps))
    if mode == "rtc":
        info.supports_rtc = False
        with pytest.raises(NotImplementedError, match="does not support RTC"):
            validate_execution_config(info, replace(execution, action_steps=3))


@pytest.fixture
def control(state, clock):
    def build(*, mode="sync", action_steps=4, prefetch_steps=1):
        events = []
        model = SimpleNamespace(future=None, poll=lambda: None, predict=Mock())

        def send_action(command, *, expires_ns, on_failure):
            events.append(("send", command))
            return clock.now

        execution = ExecutionConfig(control_dt_s=.05, mode=mode, action_steps=action_steps, prefetch_steps=prefetch_steps)
        rollout = Rollout(
            state, SimpleNamespace(execution=execution),
            SimpleNamespace(n_obs_steps=2, n_action_steps=2, future_steps=6),
            episode_cancel_epoch=state.motion.cancel_epoch,
            robot=SimpleNamespace(send_action=send_action, check_motion_allowed=lambda: None),
            observations=SimpleNamespace(needs=ObservationNeeds(), project=lambda row: row),
            sensors=None, action_mapper=None, model=model, max_duration_s=None,
            index=1, output_dir=None, record_raw=True, effective_parameters={},
        )
        rollout.scheduler.started_ns = clock.now
        rollout.history.append({"joint_state": np.zeros(19)})
        row, raw = {"joint_state": np.ones(19)}, object()
        rollout.sample_observation = lambda: (row, raw)
        rollout.recording_issue = lambda row: None
        rollout.prepare_command = lambda action, row: (RobotCommand(action[:7], action[7:]), None)
        rollout.recording.recorder = SimpleNamespace(
            submission_failures=[],
            mark_gap=lambda: events.append(("gap",)),
            append=lambda *args, **kwargs: events.append(("append",)),
        )
        return rollout, clock, events

    return build


@pytest.mark.parametrize("mode", ["sync", "async", "rtc"])
def test_first_prediction_uses_observation_history(control, mode):
    rollout, _, _ = control(mode=mode)

    rollout.step_control()

    rollout.model.predict.assert_called_once_with(tuple(rollout.history), reset_episode=True)
    assert rollout.scheduler.query is not None
    assert rollout.scheduler.query.handoff_slot == (0 if mode == "async" else 1)


def test_rtc_prefetch_uses_prefix_and_committed_progress(control):
    rollout, clock, events = control(mode="rtc", prefetch_steps=2)
    schedule = rollout.scheduler
    actions = np.arange(6 * 19, dtype=float).reshape(6, 19)
    rollout.step_control()
    schedule.receive(actions)
    for _ in range(3):
        clock.now += schedule.dt_ns
        rollout.step_control()

    assert rollout.model.predict.call_count == 2
    call = rollout.model.predict.call_args
    assert call.args == (tuple(rollout.history),)
    assert call.kwargs["reset_episode"] is False
    assert call.kwargs["delay_steps"] == 2
    assert call.kwargs["rtc_guidance_cap"] == rollout.runtime.execution.rtc_guidance_cap
    np.testing.assert_array_equal(call.kwargs["rtc_prefix"], actions[2:])
    following = actions + 1000
    schedule.receive(following)
    for _ in range(2):
        clock.now += schedule.dt_ns
        rollout.step_control()
    sent = [event[1].arm_qpos for event in events if event[0] == "send"]
    np.testing.assert_array_equal(sent, np.vstack([actions[:4], following[2]])[:, :7])


@pytest.mark.parametrize("mode,action_index", [("sync", 1), ("async", 2), ("rtc", 1)])
def test_skipped_slot_preserves_valid_plan_and_records_gap(control, mode, action_index):
    rollout, clock, events = control(mode=mode)
    actions = np.arange(4 * 19, dtype=float).reshape(4, 19)
    plan = ActionChunk(actions, anchor_slot=0, deadline_ns=clock.now + 6 * rollout.scheduler.dt_ns, cursor=1)
    rollout.scheduler.plan = plan
    rollout.scheduler.advance(clock.now)
    rollout.scheduler.reset_pending = False
    clock.now += 2 * rollout.scheduler.dt_ns

    rollout.step_control()

    assert rollout.result.skipped_slots == 1
    assert rollout.scheduler.plan is plan
    assert not rollout.scheduler.reset_pending
    assert not rollout.finished
    assert len(rollout.history) == 2
    np.testing.assert_array_equal(rollout.history[0]["joint_state"], np.zeros(19))
    np.testing.assert_array_equal(rollout.history[1]["joint_state"], np.ones(19))
    assert [event[0] for event in events] == ["send", "gap", "append"]
    command = events[0][1]
    np.testing.assert_array_equal(command.arm_qpos, actions[action_index, :7])
    np.testing.assert_array_equal(command.hand_qpos, actions[action_index, 7:])
    rollout.model.predict.assert_not_called()


@pytest.mark.parametrize("interrupt", ["request_stop", "request_quit", "request_emergency_stop"])
def test_interrupted_operation_cannot_resume_old_plan(control, connected_robot, mailbox, interrupt):
    rollout, clock, events = control(mode="rtc", action_steps=1)
    rollout.step_control()
    rollout.scheduler.receive(np.zeros((6, 19)))
    clock.now += rollout.scheduler.dt_ns
    rollout.step_control()
    assert rollout.scheduler.plan is not None and rollout.scheduler.query is not None
    events.clear()
    clock.now += rollout.scheduler.dt_ns
    state = rollout.runtime_state
    getattr(state.motion, interrupt)()
    # 后续准备清 stop 也不能让旧操作重新获得提交权限。
    state.motion.stop_signal.clear()

    with pytest.raises(OperationCancelled):
        rollout.step_control()

    assert events == []
    assert state.motion.stop_signal.is_set()
    rollout.stop(interrupt)
    late_prediction = Future()
    late_prediction.set_result(np.ones((4, 19)))
    rollout.model.poll = Mock(return_value=late_prediction)
    rollout.poll_model()
    assert rollout.finished
    assert rollout.scheduler.plan is None and rollout.scheduler.query is None
    assert not rollout.history and rollout.scheduler.reset_pending
    if interrupt == "request_stop":
        assert state.begin_trial(state.motion.cancel_epoch)
        state.motion.stop_signal.clear()
        rollout.step()
        assert events == []
        assert mailbox.take_goal() is None
        # 新操作可以发布自己的保持指令。
        published = connected_robot.send_action(RobotCommand(arm_hold=True), expires_ns=clock.now + rollout.scheduler.dt_ns)
        hold = mailbox.take_goal()
        assert hold["hold"] and hold["published_ns"] == published


@pytest.mark.parametrize("mode", ["sync", "async", "rtc"])
@pytest.mark.parametrize("offset_ns", [-1, 0, 1])
def test_prediction_deadline_at_mailbox(control, connected_robot, mailbox, mode, offset_ns):
    """模拟选取动作后发生调度延迟，检查实际邮箱是否接纳。"""
    rollout, clock, events = control(mode=mode)
    deadline = clock.now + 1_000
    robot = connected_robot
    rollout.robot = robot
    action = np.concatenate((robot.arm_lower, robot.hand_upper))
    rollout.scheduler.plan = ActionChunk(np.tile(action, (4, 1)), 0, deadline)
    rollout.scheduler.reset_pending = False

    def publish(command, *, expires_ns):
        clock.now = deadline + offset_ns
        return mailbox.publish_goal(command, expires_ns=expires_ns)

    robot.arm.submit.side_effect = publish
    if offset_ns < 0:
        rollout.step_control()
        goal = mailbox.take_goal()
        assert goal is not None and goal["published_ns"] == deadline - 1
        assert goal["expires_ns"] == deadline
        assert robot.hand.send_position.call_args.kwargs["deadline_ns"] == deadline
        assert [event[0] for event in events] == ["append"]
    else:
        # 最后一次策略侧检查已通过，过期发生在邮箱接纳处。
        with pytest.raises(CommandExpired):
            rollout.step_control()
        assert mailbox.take_goal() is None
        assert rollout.runtime_state.motion.stop_signal.is_set()
        robot.hand.send_position.assert_not_called()
        assert rollout.scheduler.plan.cursor == 0
        assert events == []


def test_long_prediction_preserves_command_lease_and_hand_feedback_deadline(control, connected_robot, mailbox):
    rollout, clock, _ = control()
    rollout.robot = robot = connected_robot
    action = np.concatenate((robot.arm_lower, robot.hand_upper))
    rollout.scheduler.plan = ActionChunk(np.tile(action, (4, 1)), 0, clock.now + COMMAND_LEASE_NS + 1)
    stamp = int(robot.hand_feedback.snapshot()["timestamp_ns"][0])

    rollout.step_control()

    assert mailbox.take_goal()["expires_ns"] == clock.now + COMMAND_LEASE_NS
    feedback_deadline = stamp + int(robot.hand_config.feedback_max_age_s * 1e9)
    assert robot.hand.send_position.call_args.kwargs["deadline_ns"] == feedback_deadline


def test_rollout_reports_active_arm_expiry(control, connected_robot):
    rollout, _, events = control()
    rollout.robot = connected_robot
    connected_robot.arm.stop_reason = "command_expired"
    rollout.runtime_state.motion.stop_signal.set()
    rollout.prepare = Mock()
    connected_robot.stop = Mock()

    result = rollout.run(poll_operator=Mock())

    assert result.termination_details == "command_expired"
    assert rollout.runtime_state.motion.stop_signal.is_set()
    connected_robot.stop.assert_called_once()
    assert events == []


@pytest.mark.parametrize("mode", ["sync", "async", "rtc"])
def test_prediction_expires_during_mapping(control, mode):
    rollout, clock, events = control(mode=mode)
    deadline = clock.now + 1_000
    rollout.scheduler.plan = ActionChunk(np.zeros((4, 19)), 0, deadline)
    prepare = rollout.prepare_command

    def map_at_deadline(action, row):
        clock.now = deadline
        return prepare(action, row)

    rollout.prepare_command = map_at_deadline
    rollout.step_control()

    assert rollout.result.termination_details == "prediction_expired"
    assert rollout.runtime_state.motion.stop_signal.is_set()
    assert events == []


@pytest.mark.parametrize("mode", ["sync", "async", "rtc"])
def test_valid_prediction_replaces_expired_active_goal(control, connected_robot, arm_owner, mode):
    rollout, clock, _ = control(mode=mode, action_steps=1)
    rollout.robot = robot = connected_robot
    old_action = np.concatenate((robot.arm_config.home_qpos, robot.hand_upper))
    deadline = clock.now + 2 * rollout.scheduler.dt_ns
    rollout.scheduler.plan = ActionChunk(np.tile(old_action, (4, 1)), 0, deadline)
    rollout.scheduler.reset_pending = False
    rollout.step_control()
    assert arm_owner.tick(clock.now) == clock.now
    assert arm_owner.active["expires_ns"] == deadline

    if mode == "sync":
        clock.now += rollout.scheduler.dt_ns
        rollout.step_control()  # Sync requests the successor after consuming the chunk.
    new_action = old_action.copy()
    new_action[0] += 0.1
    rollout.scheduler.receive(np.tile(new_action, (rollout.policy_info.future_steps, 1)))
    new_deadline = rollout.scheduler.query.deadline_ns
    clock.now = deadline
    rollout.step_control()

    assert arm_owner.tick(clock.now) == clock.now
    np.testing.assert_array_equal(arm_owner.active["q_goal"], new_action[:7])
    assert arm_owner.active["expires_ns"] == new_deadline
    assert arm_owner.driver.api.set_servo_angle_j.call_count == 2
    assert not rollout.runtime_state.motion.stop_signal.is_set()


def test_rtc_partial_submission_never_commits_ik_or_complete_raw(control, connected_robot, mailbox, sdk_hand):
    from dexmani_real.robot.xhand.driver import COMMUNICATION_CRC_ERROR_CODE

    rollout, clock, events = control(mode="rtc")
    robot = connected_robot
    rollout.robot = robot
    action = np.concatenate((robot.arm_lower, robot.hand_upper))
    plan = ActionChunk(np.tile(action, (4, 1)), 0, clock.now + rollout.scheduler.dt_ns * 4, cursor=1)
    rollout.scheduler.plan = plan
    rollout.scheduler.reset_pending = False
    rollout.prepare_command = lambda selected, row: (
        RobotCommand(selected[:7], selected[7:]), robot.arm_lower,
    )
    robot.hand = sdk_hand
    sdk_hand.control.send_command.return_value = SimpleNamespace(error_code=COMMUNICATION_CRC_ERROR_CODE)
    rollout.step_control()
    assert mailbox.take_goal() is not None
    assert mailbox.stop.is_set()
    assert rollout.result.termination_details == "XHand command delivery unconfirmed after write CRC replies"
    assert plan.cursor == 1 and rollout.scheduler.plan is None and rollout.ik_reference is None
    assert events == []


@pytest.mark.parametrize("stage,hand_status,outcome", [
    ("pre_write", "rejected_before_write", "partial_submission"),
    ("crc", "write_attempted_unconfirmed", "submission_unknown"),
    ("late", "write_attempted_unconfirmed", "submission_unknown"),
    ("postcheck", "sdk_reply_received", "partial_submission"),
    ("precheck", "not_attempted", "rejected_before_any_submission"),
    ("complete", "sdk_reply_received", "complete_submission"),
])
def test_policy_submission_artifacts(control, episode_io, mailbox, stage, hand_status, outcome):
    import json
    from pathlib import Path

    from dexmani_real.data.raw import RawReader
    from dexmani_real.robot.xhand.driver import COMMUNICATION_CRC_ERROR_CODE

    robot, row, recorder = episode_io("policy_rollout")
    rollout, clock, _ = control(mode="rtc")
    rollout.robot, rollout.recording.recorder = robot, recorder
    rollout.sample_observation = lambda: ({"joint_state": np.ones(19)}, row)
    action = np.concatenate((robot.arm_lower, robot.hand_upper))
    deadline = clock.now + 1000
    rollout.scheduler.plan = ActionChunk(np.tile(action, (4, 1)), 0, deadline, cursor=1)
    rollout.scheduler.reset_pending = False
    rollout.prepare_command = lambda selected, row: (RobotCommand(selected[:7], selected[7:]), robot.arm_lower)

    def publish(command, *, expires_ns):
        stamp = mailbox.publish_goal(command, expires_ns=expires_ns)
        if stage == "pre_write":
            clock.now = deadline
        return stamp

    service_error = OSError(stage)
    if stage == "precheck":
        robot.check_services = Mock(side_effect=service_error)

    def write(*args):
        if stage == "late":
            clock.now = deadline
        if stage == "postcheck":
            robot.check_services = Mock(side_effect=service_error)
        return SimpleNamespace(error_code=COMMUNICATION_CRC_ERROR_CODE if stage == "crc" else 0)

    robot.arm.submit.side_effect = publish
    robot.hand.control.send_command.side_effect = write
    if stage in {"precheck", "postcheck"}:
        with pytest.raises(OSError) as caught:
            rollout.step_control()
        assert caught.value is service_error
        assert rollout.scheduler.plan.cursor == 1 and rollout.ik_reference is None
    elif stage == "pre_write":
        with pytest.raises(CommandExpired):
            rollout.step_control()
    else:
        rollout.step_control()
    assert robot.last_submission.outcome == outcome
    assert robot.last_submission.hand_status == hand_status
    goal = mailbox.take_goal()
    assert (goal is None) == (stage == "precheck")
    assert mailbox.stop.is_set() == (stage != "complete")
    assert robot.hand_feedback_pending == (stage in {"crc", "late"})
    if not rollout.finished:
        rollout.stop(stage)
    assert rollout.recording.finish(rollout.result.termination_reason)
    raw = rollout.snapshot_result().raw
    if stage == "complete":
        assert raw["submission_failure_path"] is None
        with RawReader(raw["path"]) as reader:
            assert reader.num_frames == 1
            np.testing.assert_equal(reader["action_arm_joint_target"][0], action[:7])
            np.testing.assert_equal(reader["action_hand_joint_target"][0], action[7:])
        return
    assert raw["row_count"] == 0 and raw["status"] == "not_published"
    path = Path(raw["submission_failure_path"])
    data = json.loads(path.read_text())
    assert data["episode"] + ".submission-failures.json" == path.name
    assert data["collection_source"] == "policy_rollout"
    event, = data["events"]
    assert event["arm_published_ns"] == (None if goal is None else goal["published_ns"])
    assert event["expires_ns"] == deadline
    assert event["requested_hand_rad"] == robot.hand_upper.tolist()
    assert event["requested_arm_rad"] == robot.arm_lower.tolist()
    assert event["outcome"] == outcome and event["hand_status"] == hand_status
    assert event["exception_type"] == robot.last_submission.exception_type
    if stage in {"postcheck", "precheck"}:
        assert event["failure_stage"] == "runtime_" + stage
        assert event["message"] == str(service_error)
    if stage in {"precheck", "pre_write"}:
        assert event["hand_writes"] == []
    else:
        write, = event["hand_writes"]
        assert (write["reply_ns"] >= event["hand_deadline_ns"]) == (stage == "late")
        assert write["return_code"] == (COMMUNICATION_CRC_ERROR_CODE if stage == "crc" else 0)


@pytest.mark.parametrize("mode", ["joint", "eef", "eef_outside"])
def test_policy_maps_and_publishes_only_accepted_targets(control, connected_robot, mailbox, mode):
    from dexmani_real.config.real import RealConfig
    from dexmani_real.control.actions import ActionMapper
    from dexmani_real.geometry.pose import encode_eef_pose

    rollout, clock, _ = control()
    robot = connected_robot
    cfg = RealConfig(execution=rollout.runtime.execution)
    if mode == "eef_outside":
        cfg = replace(cfg, environment=replace(
            cfg.environment, workspace=replace(cfg.environment.workspace, x_min=0.70),
        ))
    rollout.runtime = cfg
    rollout.robot = robot
    del rollout.prepare_command  # Exercise the real mapper through step_control.
    action_mode = "joint" if mode == "joint" else "eef"
    rollout.policy_info.action_mode = action_mode
    rollout.action_mapper = ActionMapper.for_mode(
        action_mode, arm=cfg.arm, hand=cfg.hand, motion=cfg.motion, environment=cfg.environment,
    )
    row = robot.read_state()
    q = np.asarray(cfg.arm.home_qpos)
    row.arm["qpos"] = q
    rollout.sample_observation = lambda: (row, row)
    if mode == "joint":
        target = q.copy()
        target[0] = cfg.arm.joint_limit_upper[0] + 1
    else:
        target = encode_eef_pose(rollout.action_mapper.solver.fk.forward(q))
        target[0] += 0.01
    action = np.r_[target, cfg.hand.home_qpos_rad]
    plan = ActionChunk(np.tile(action, (4, 1)), 0, clock.now + COMMAND_LEASE_NS)
    rollout.scheduler.plan = plan
    rollout.step_control()
    goal = mailbox.take_goal()
    if mode == "eef_outside":
        assert goal is None and rollout.scheduler.plan is None and plan.cursor == 0 and rollout.ik_reference is None
        assert "final_eef_workspace" in rollout.result.termination_details
        robot.hand.send_position.assert_not_called()
    else:
        assert rollout.scheduler.plan.cursor == 1
        robot.hand.send_position.assert_called_once()
        if mode == "joint":
            assert goal["q_goal"][0] == cfg.arm.joint_limit_upper[0]
        else:
            np.testing.assert_array_equal(rollout.ik_reference.command, goal["q_goal"])
            assert rollout.ik_reference.submitted_ns == goal["published_ns"]


def test_callers_handled_error_does_not_stop_or_skip_control_row(control):
    rollout, _, events = control()
    try:
        raise ValueError("already handled by caller")
    except ValueError:
        rollout.step_control()
    assert not rollout.runtime_state.motion.stop_signal.is_set()
    assert events == [("append",)]


def test_failed_prediction_submission_keeps_reset(control):
    rollout, _, _ = control()
    failure = RuntimeError("worker already closing")
    rollout.model.predict.side_effect = failure
    with pytest.raises(RuntimeError) as caught:
        rollout.step_control()
    assert caught.value is failure
    assert rollout.scheduler.reset_pending and rollout.scheduler.query is None


@pytest.mark.parametrize("when", ["stopped", "deadline"])
def test_late_prediction_failure_propagates(control, when):
    rollout, clock, events = control(mode="async")
    rollout.step_control()
    deadline = rollout.scheduler.query.deadline_ns
    future = Future()
    failure = RuntimeError("prediction failed")
    future.set_exception(failure)
    events.clear()
    if when == "stopped":
        rollout.stop("operator")
        rollout.model.poll = lambda: future
        with pytest.raises(RuntimeError) as caught:
            rollout.poll_model()
    else:
        clock.now = deadline
        # The computation fails between the control poll and the final expiry check.
        rollout.model.poll = Mock(side_effect=[None, future])
        with pytest.raises(RuntimeError) as caught:
            rollout.step_control()
    assert caught.value is failure and rollout.scheduler.plan is None
    assert events == []


def test_successor_arriving_during_mapping_waits_for_remapping(control, connected_robot, mailbox):
    rollout, clock, _ = control(mode="async", action_steps=1)
    rollout.robot = connected_robot
    schedule = rollout.scheduler
    deadline = clock.now + schedule.dt_ns
    action = np.r_[connected_robot.arm_lower, connected_robot.hand_upper]
    schedule.plan = ActionChunk(action[None], 0, deadline)
    future = Future()
    successor = np.tile(action, (6, 1))
    successor[:, 0] += np.arange(6) * .01
    prepare = rollout.prepare_command

    def map_at_deadline(action, row):
        clock.now = deadline
        future.set_result(successor)
        rollout.model.poll = lambda: future
        return prepare(action, row)

    rollout.prepare_command = map_at_deadline
    rollout.step_control()
    assert mailbox.take_goal() is None and not rollout.finished
    assert schedule.plan.deadline_ns == schedule.started_ns + 6 * schedule.dt_ns
    rollout.model.poll = lambda: None
    rollout.prepare_command = prepare
    rollout.step_control()
    goal = mailbox.take_goal()
    np.testing.assert_array_equal(goal["q_goal"], successor[1, :7])
    assert goal["expires_ns"] == schedule.plan.deadline_ns


def test_duration_reached_after_complete_submission_keeps_raw_action(control):
    rollout, clock, _ = control()
    schedule = rollout.scheduler
    rollout.max_duration_ns = schedule.dt_ns
    schedule.plan = ActionChunk(np.ones((4, 19)), 0, clock.now + 5 * schedule.dt_ns)
    append = rollout.recording.recorder.append = Mock(return_value=None)

    def send(command, **kwargs):
        clock.now += schedule.dt_ns
        return clock.now

    rollout.robot.send_action = send
    rollout.step_control()
    assert rollout.result.termination_reason == "duration_complete"
    assert schedule.plan is None and schedule.reset_pending
    append.assert_called_once()
    np.testing.assert_array_equal(append.call_args.args[1].arm_qpos, np.ones(7))


def test_repeated_hoi_hold_drains_worker_before_reset_and_new_segment(control, monkeypatch):
    from threading import Event

    from dexmani_real.deployment.inference import PolicyWorker

    rollout, clock, events = control()
    schedule = rollout.scheduler
    t0 = clock.now
    rollout.observations.needs = ObservationNeeds(hoi=True)
    rollout.robot.hand_feedback_pending = False
    rollout.recording.recorder.check_error = Mock()
    rollout.sensors = SimpleNamespace(channels=object())
    rollout._refresh_hoi_hold = Mock()
    available = True
    monkeypatch.setattr("dexmani_real.deployment.rollout.check_hoi_status",
                        lambda *_: [] if available else ["hoi_unavailable"])
    rollout.sample_observation = lambda **_: (
        SimpleNamespace(hoi={"timestamp_ns": clock.now} if available else None), object(),
    )
    rollout.observations.project = lambda row: row.hoi["timestamp_ns"]
    model = Mock(info=SimpleNamespace(observation_fields=("object_pointcloud",)))
    model.agent.normalization_dims = {"object_pointcloud": 3}
    gate = Event()
    histories = []

    def predict(history):
        histories.append(history)
        assert gate.wait(3)
        return np.full((6, 19), len(histories))

    model.predict.side_effect = predict
    worker = rollout.model = PolicyWorker(lambda: model, build_observation=lambda rows: rows)

    def step(slot):
        clock.now = t0 + slot * schedule.dt_ns
        rollout.step()

    try:
        worker.load()
        worker.future.result(timeout=3)
        worker.poll()
        rollout.history.clear()
        step(0)
        old_future = worker.future
        available = False
        step(1)
        assert rollout.state == "HOI_HOLD" and not rollout.history and schedule.query is None
        available = True
        step(3)
        assert rollout.state == "HOI_HOLD" and worker.future is old_future
        gate.set()
        old_future.result(timeout=3)
        step(4)
        assert rollout.state == "RESUMING" and schedule.plan is None
        step(5)
        worker.future.result(timeout=3)
        available = False
        step(6)
        assert rollout.state == "HOI_HOLD" and schedule.query is None
        available = True
        step(7)
        step(8)
        worker.future.result(timeout=3)
        assert rollout.state == "RESUMING"
        step(9)
        assert rollout.state == "RUNNING" and schedule.started_ns == t0
        assert rollout.result.skipped_slots == 1
        assert [event[0] for event in events] == ["append", "gap", "send", "append"]
        assert histories == [(t0 + i * schedule.dt_ns,) * 2 for i in (0, 5, 8)]
        assert model.reset_episode.call_count == 3
        np.testing.assert_array_equal(events[-2][1].arm_qpos, np.full(7, 3))
    finally:
        gate.set()
        worker.close().result(timeout=3)
