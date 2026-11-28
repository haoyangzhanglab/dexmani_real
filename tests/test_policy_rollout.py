"""用设备替身验证执行窗口、预测请求和跳帧录制。"""

from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.deployment.preflight import validate_execution_config
from dexmani_real.deployment.rollout import ActionChunk, Rollout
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
    events = []
    model = SimpleNamespace(future=None, poll=lambda: None, predict=Mock())

    def send_action(command, *, expires_ns, on_failure):
        events.append(("send", command))
        return clock.now

    rollout = Rollout(
        state,
        SimpleNamespace(execution=ExecutionConfig(control_dt_s=.05, action_steps=4)),
        SimpleNamespace(n_obs_steps=2, n_action_steps=2, future_steps=6),
        episode_cancel_epoch=state.motion.cancel_epoch,
        robot=SimpleNamespace(send_action=send_action, check_motion_allowed=lambda: None),
        observations=SimpleNamespace(needs=ObservationNeeds(), project=lambda row: row),
        sensors=None, action_mapper=None, model=model, max_duration_s=None,
        index=1, output_dir=None, record_raw=True, effective_parameters={},
    )
    rollout.started_ns = clock.now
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


@pytest.mark.parametrize("mode", ["sync", "async", "rtc"])
def test_first_prediction_uses_observation_history(control, mode):
    rollout, _, _ = control
    rollout.execution = replace(rollout.execution, mode=mode)

    assert rollout.select_action(0) is None

    rollout.model.predict.assert_called_once_with(tuple(rollout.history), reset_episode=True)
    assert rollout.query is not None
    assert rollout.query.handoff_slot == (0 if mode == "async" else 1)


def test_rtc_prefetch_uses_prefix_and_committed_progress(control):
    rollout, clock, _ = control
    rollout.execution = replace(rollout.execution, mode="rtc", prefetch_steps=2)
    actions = np.arange(6 * 19, dtype=float).reshape(6, 19)
    rollout.plan = ActionChunk(actions, anchor_slot=0, deadline_ns=clock.now + 6 * rollout.dt_ns)
    rollout.cursor = 2
    rollout.reset_pending = False
    clock.now += 2 * rollout.dt_ns

    plan, action = rollout.select_action(2)
    np.testing.assert_array_equal(action, actions[2])

    rollout.model.predict.assert_called_once()
    call = rollout.model.predict.call_args
    assert call.args == (tuple(rollout.history),)
    assert call.kwargs["reset_episode"] is False
    assert call.kwargs["delay_steps"] == 2
    assert call.kwargs["rtc_guidance_cap"] == rollout.execution.rtc_guidance_cap
    np.testing.assert_array_equal(call.kwargs["rtc_prefix"], actions[2:])
    following = actions + 1000
    rollout.query.result = following
    rollout.cursor = 3
    clock.now += rollout.dt_ns
    current, action = rollout.select_action(3)
    assert current is plan
    np.testing.assert_array_equal(action, actions[3])
    rollout.cursor = 4
    clock.now += rollout.dt_ns
    current, action = rollout.select_action(4)
    assert current is not plan
    np.testing.assert_array_equal(action, following[2])


@pytest.mark.parametrize("mode,action_index", [("sync", 1), ("async", 2), ("rtc", 1)])
def test_skipped_slot_preserves_valid_plan_and_records_gap(control, mode, action_index):
    rollout, clock, events = control
    rollout.execution = replace(rollout.execution, mode=mode)
    actions = np.arange(4 * 19, dtype=float).reshape(4, 19)
    plan = ActionChunk(actions, anchor_slot=0, deadline_ns=clock.now + 6 * rollout.dt_ns)
    rollout.plan = plan
    rollout.last_slot = 0
    rollout.cursor = 1
    rollout.reset_pending = False
    clock.now += 2 * rollout.dt_ns

    rollout.step_control()

    assert rollout.result.skipped_slots == 1
    assert rollout.plan is plan
    assert not rollout.reset_pending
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
    rollout, clock, events = control
    assert rollout.select_action(0) is None
    assert rollout.query is not None
    rollout.plan = ActionChunk(np.zeros((4, 19)), anchor_slot=0, deadline_ns=clock.now + 10 * rollout.dt_ns)
    rollout.reset_pending = False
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
    assert rollout.plan is None and rollout.query is None
    assert not rollout.history and rollout.reset_pending
    if interrupt == "request_stop":
        assert state.begin_trial(state.motion.cancel_epoch)
        state.motion.stop_signal.clear()
        rollout.step()
        assert events == []
        assert mailbox.take_goal() is None
        # 新操作可以发布自己的保持指令。
        published = connected_robot.send_action(RobotCommand(arm_hold=True), expires_ns=clock.now + rollout.dt_ns)
        hold = mailbox.take_goal()
        assert hold["hold"] and hold["published_ns"] == published


@pytest.mark.parametrize("mode", ["sync", "async", "rtc"])
@pytest.mark.parametrize("offset_ns", [-1, 0, 1])
def test_prediction_deadline_at_mailbox(control, connected_robot, mailbox, mode, offset_ns):
    """模拟选取动作后发生调度延迟，检查实际邮箱是否接纳。"""
    rollout, clock, events = control
    rollout.execution = replace(rollout.execution, mode=mode)
    deadline = clock.now + 1_000
    robot = connected_robot
    rollout.robot = robot
    action = np.concatenate((robot.arm_lower, robot.hand_upper))
    rollout.plan = ActionChunk(np.tile(action, (4, 1)), 0, deadline)
    rollout.reset_pending = False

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
        assert rollout.cursor == 0
        assert events == []


def test_long_prediction_preserves_command_lease_and_hand_feedback_deadline(control, connected_robot, mailbox):
    rollout, clock, _ = control
    rollout.robot = robot = connected_robot
    action = np.concatenate((robot.arm_lower, robot.hand_upper))
    rollout.plan = ActionChunk(np.tile(action, (4, 1)), 0, clock.now + COMMAND_LEASE_NS + 1)
    stamp = int(robot.hand_feedback.snapshot()["timestamp_ns"][0])

    rollout.step_control()

    assert mailbox.take_goal()["expires_ns"] == clock.now + COMMAND_LEASE_NS
    feedback_deadline = stamp + int(robot.hand_config.feedback_max_age_s * 1e9)
    assert robot.hand.send_position.call_args.kwargs["deadline_ns"] == feedback_deadline


def test_rollout_reports_active_arm_expiry(control, connected_robot):
    rollout, _, events = control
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
    rollout, clock, events = control
    rollout.execution = replace(rollout.execution, mode=mode)
    deadline = clock.now + 1_000
    rollout.plan = ActionChunk(np.zeros((4, 19)), 0, deadline)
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
    rollout, clock, _ = control
    rollout.robot = robot = connected_robot
    rollout.execution = replace(rollout.execution, mode=mode, action_steps=1)
    old_action = np.concatenate((robot.arm_config.home_qpos, robot.hand_upper))
    deadline = clock.now + 2 * rollout.dt_ns
    rollout.plan = ActionChunk(np.tile(old_action, (4, 1)), 0, deadline)
    rollout.reset_pending = False
    rollout.step_control()
    assert arm_owner.tick(clock.now) == clock.now
    assert arm_owner.active["expires_ns"] == deadline

    if mode == "sync":
        clock.now += rollout.dt_ns
        rollout.step_control()  # Sync requests the successor after consuming the chunk.
    new_action = old_action.copy()
    new_action[0] += 0.1
    rollout.query.result = np.tile(new_action, (rollout.policy_info.future_steps, 1))
    new_deadline = rollout.query.deadline_ns
    clock.now = deadline
    rollout.step_control()

    assert arm_owner.tick(clock.now) == clock.now
    np.testing.assert_array_equal(arm_owner.active["q_goal"], new_action[:7])
    assert arm_owner.active["expires_ns"] == new_deadline
    assert arm_owner.driver.api.set_servo_angle_j.call_count == 2
    assert not rollout.runtime_state.motion.stop_signal.is_set()


def test_rtc_partial_submission_never_commits_ik_or_complete_raw(control, connected_robot, mailbox, sdk_hand):
    from dexmani_real.robot.xhand.driver import COMMUNICATION_CRC_ERROR_CODE

    rollout, clock, events = control
    robot = connected_robot
    rollout.robot = robot
    rollout.execution = replace(rollout.execution, mode="rtc")
    action = np.concatenate((robot.arm_lower, robot.hand_upper))
    rollout.plan = ActionChunk(np.tile(action, (4, 1)), 0, clock.now + rollout.dt_ns * 4)
    rollout.reset_pending = False
    rollout.cursor = 1
    stop = rollout.stop

    def stop_after_partial(detail):
        # stop 会清空游标与 IK 参考，在收尾入口检查提交是否推进。
        assert rollout.cursor == 1 and rollout.ik_reference is None
        stop(detail)

    rollout.stop = stop_after_partial
    rollout.prepare_command = lambda selected, row: (
        RobotCommand(selected[:7], selected[7:]), robot.arm_lower,
    )
    robot.hand = sdk_hand
    sdk_hand.control.send_command.return_value = SimpleNamespace(error_code=COMMUNICATION_CRC_ERROR_CODE)
    rollout.step_control()
    assert mailbox.take_goal() is not None
    assert mailbox.stop.is_set()
    assert rollout.result.termination_details == "XHand command delivery unconfirmed after write CRC replies"
    assert rollout.cursor == 0 and rollout.ik_reference is None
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
    rollout, clock, _ = control
    rollout.robot, rollout.recording.recorder = robot, recorder
    rollout.sample_observation = lambda: ({"joint_state": np.ones(19)}, row)
    rollout.execution = replace(rollout.execution, mode="rtc")
    action = np.concatenate((robot.arm_lower, robot.hand_upper))
    deadline = clock.now + 1000
    rollout.plan = ActionChunk(np.tile(action, (4, 1)), 0, deadline)
    rollout.reset_pending = False
    rollout.cursor = 1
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
        assert rollout.cursor == 1 and rollout.ik_reference is None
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

    rollout, clock, _ = control
    robot = connected_robot
    cfg = RealConfig()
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
    rollout.plan = ActionChunk(np.tile(action, (4, 1)), 0, clock.now + COMMAND_LEASE_NS)
    rollout.step_control()
    goal = mailbox.take_goal()
    if mode == "eef_outside":
        assert goal is None and rollout.cursor == 0 and rollout.ik_reference is None
        assert "final_eef_workspace" in rollout.result.termination_details
        robot.hand.send_position.assert_not_called()
    else:
        assert rollout.cursor == 1
        robot.hand.send_position.assert_called_once()
        if mode == "joint":
            assert goal["q_goal"][0] == cfg.arm.joint_limit_upper[0]
        else:
            np.testing.assert_array_equal(rollout.ik_reference.command, goal["q_goal"])
            assert rollout.ik_reference.submitted_ns == goal["published_ns"]


def test_callers_handled_error_does_not_stop_or_skip_control_row(control):
    rollout, _, events = control
    try:
        raise ValueError("already handled by caller")
    except ValueError:
        rollout.step_control()
    assert not rollout.runtime_state.motion.stop_signal.is_set()
    assert events == [("append",)]
