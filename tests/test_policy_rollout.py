"""用设备替身验证执行窗口、预测请求和跳帧录制。"""

from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.deployment.preflight import validate_execution_config
from dexmani_real.deployment.rollout import Rollout
from dexmani_real.deployment.schedule import ActionChunk
from dexmani_real.robot.commands import RobotCommand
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
def control(monkeypatch):
    import dexmani_real.deployment.rollout as module

    clock = SimpleNamespace(now=1_000_000_000)
    monkeypatch.setattr(module.time, "monotonic_ns", lambda: clock.now)
    monkeypatch.setattr(module, "check_observation", lambda *args, **kwargs: [])
    events = []
    model = SimpleNamespace(future=None, poll=lambda: None, predict=Mock())

    def send_action(command, *, expires_ns):
        events.append(("send", command))
        return clock.now

    rollout = Rollout(
        SimpleNamespace(cancel_epoch=1, requests_allow_motion=lambda: True, stop_signal=Event()),
        SimpleNamespace(execution=ExecutionConfig(control_dt_s=.05, action_steps=4)),
        SimpleNamespace(n_obs_steps=2, n_action_steps=2, future_steps=6),
        episode_cancel_epoch=1,
        robot=SimpleNamespace(send_action=send_action, check=lambda: None),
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
    rollout.recorder = SimpleNamespace(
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

    np.testing.assert_array_equal(rollout.select_action(2), actions[2])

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
    np.testing.assert_array_equal(rollout.select_action(3), actions[3])
    rollout.cursor = 4
    clock.now += rollout.dt_ns
    np.testing.assert_array_equal(rollout.select_action(4), following[2])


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
