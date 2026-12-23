import json
from types import SimpleNamespace

import numpy as np
import pytest

from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.real import RealConfig
from dexmani_real.configs.xhand import HandConfig
from dexmani_real.deploy import rollout
from dexmani_real.deploy.scheduler import ActionScheduler
from dexmani_real.devices.authority import MotionAuthority
from dexmani_real.devices.commands import CommandStream
from dexmani_real.devices.hand.standstill import HandStandstillTracker
from dexmani_real.runtime import episode as runtime_episode
from dexmani_real.runtime import streams
from dexmani_real.runtime.record import EpisodeRecorder

START = 1_000_000_000
DT = 62_500_000


def scheduler(mode, max_age=0.25):
    execution = ExecutionConfig(
        control_dt_s=DT / 1e9, mode=mode, action_steps=3, prefetch_steps=1, max_prediction_age_s=max_age
    )
    clock = ActionScheduler(execution, 8, targets=CommandStream(DT), submission_budget_ns=15_000_000)
    clock.started_ns = START
    assert clock.advance(START) == 0
    return clock


@pytest.mark.parametrize("mode,index", [("sync", 0), ("async", 2), ("rtc", 0)])
def test_stale_request_and_skipped_slots(mode, index):
    clock = scheduler(mode)
    old = clock.select(START, source_ns=START).request
    clock.clear()
    current = clock.select(START, source_ns=START).request
    actions = np.arange(8 * 19).reshape(8, 19)
    clock.resolve(old, -actions)
    assert clock.select_ready(START).selected is None
    clock.resolve(current, actions)
    now = START
    if mode != "sync":
        assert clock.select_ready(now).selected is None
        now += 2 * DT
        assert clock.advance(now) == 1
    selected = clock.select_ready(now).selected
    assert selected.request is current
    np.testing.assert_array_equal(selected.action, actions[index])


@pytest.mark.parametrize("mode", ["async", "rtc"])
def test_first_prediction_strict_budget(mode):
    source = START - 5_000_000
    assert scheduler(mode, 0.0825).select(START, source_ns=source).window_end == "prediction_expired"
    assert scheduler(mode, 0.082500001).select(START, source_ns=source).request is not None


@pytest.fixture
def policy_episode(tmp_path):
    config = RealConfig(execution=ExecutionConfig(control_dt_s=DT / 1e9, mode="sync", action_steps=3))
    session = SimpleNamespace(
        runtime=config,
        robot=SimpleNamespace(targets=CommandStream(DT), feedback_streams=dict, hand=None),
        motion=MotionAuthority(),
        teleoperator=None,
        sensors=None,
        recording_source=None,
        inputs=SimpleNamespace(
            info=SimpleNamespace(future_steps=8, n_obs_steps=2), features=SimpleNamespace(hoi=False)
        ),
        trace_enabled=True,
        output_dir=tmp_path,
        model=SimpleNamespace(),
    )
    episode = rollout.PolicyRollout(session, epoch=1, index=1)
    episode.scheduler.started_ns = START
    return episode


@pytest.mark.parametrize("skipped,reason", [(0, b"discard_pending"), (4, b"prediction_expired")])
def test_hold_before_lease_expires_keeps_skip_reason(policy_episode, monkeypatch, skipped, reason, tmp_path):
    trial = policy_episode
    now = START + skipped * DT
    for module in (rollout, runtime_episode, streams):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic_ns=lambda: now))
    trial.targets.last = SimpleNamespace(
        arm_expires_ns=now + DT + trial.scheduler.submission_budget_ns,
        command=SimpleNamespace(arm_hold=False),
        hand_feedback_timestamp_ns=now,
    )
    trial.model.request = object()  # 上个窗口的任务仍在执行。
    trial.model.collect = lambda service: None
    trial.session.record_rgbd = False
    trial.inputs.read = lambda *args, **kwargs: SimpleNamespace(
        missing=None, require_feedback=lambda arm, hand: None, alignment_issue=lambda: None
    )
    trial.recorder = EpisodeRecorder(tmp_path, control_hz=1e9 / DT)
    holds = []
    trial.refresh_hold = lambda *, start: holds.append(start)
    trial.run_control_tick()
    assert holds == [True] and trial.phase == "RESUMING"
    assert trial.tick["skip_reason"] == reason
    assert [event[2] for event in trial.recorder.events] == ["gap", "RESUMING"]


def test_input_timeout_resets_on_recovery_only(policy_episode, monkeypatch):
    now = START
    monkeypatch.setattr(rollout, "time", SimpleNamespace(monotonic_ns=lambda: now))
    timeout = int(rollout.INITIAL_STATE_TIMEOUT_S * 1e9)
    episode = policy_episode
    episode.phase = "RESUMING"
    row = SimpleNamespace(require_feedback=lambda arm, hand: None, alignment_issue=lambda: None)
    episode._wait_input("camera_unavailable")
    now += timeout - 1
    assert episode._model_input_valid(row)

    episode._wait_input("camera_unavailable")
    now += timeout - 1
    episode._wait_input("hoi_unavailable")
    assert not episode._input_expired()
    now += 1
    assert not episode._model_input_valid(row)
    assert episode.motion.stop_signal.is_set()
    assert episode.termination_details == "model_input_timeout: hoi_unavailable"


def test_late_prediction_cannot_replace_new_request_or_lose_trace(tmp_path, policy_episode):
    episode = policy_episode
    session, clock = episode.session, episode.scheduler
    actions = np.arange(8 * 19).reshape(8, 19)

    def request_at(now):
        clock.advance(now)
        request = clock.select(now, source_ns=now).request
        assert request is not None
        episode.trace.requested(request, SimpleNamespace(control_timestamp_ns=now))
        return request

    old = request_at(START)
    clock.clear()
    current = request_at(START + DT)
    for request, predictions in ((old, -actions), (current, actions)):
        session.model.request = request
        session.model.collect = lambda service, result=predictions: (result, 123)
        accepted = episode.collect_model_task()
        if request is old:
            assert accepted is None and clock.select_ready(START + DT).selected is None
        else:
            assert accepted is current
    selected = clock.select_ready(START + DT).selected
    assert selected is not None and selected.request is current
    np.testing.assert_array_equal(selected.action, actions[0])
    trace_path = episode.trace.finish({})
    assert trace_path is not None
    trace = json.loads((tmp_path / trace_path).read_text())
    assert [item["request_slot"] for item in trace["requests"]] == [old.slot, current.slot]
    assert trace["steps"] == []
    np.testing.assert_array_equal(trace["requests"][0]["prediction"], -actions)


def test_hand_dwell_requires_fresh_distinct_samples():
    tracker = HandStandstillTracker(HandConfig())
    sample = np.zeros(1, [("timestamp_ns", "i8"), ("qpos", "f8", 12)])[0]

    def observe(ms):
        now = START + ms * 1_000_000
        sample["timestamp_ns"] = now
        return tracker.observe(sample, after_ns=START - 1, observed_ns=now + 5_000_000)

    assert [observe(ms) for ms in (0, 0, 150, 299, 300, 301)] == [False] * 4 + [True, True]
    assert tracker.confirmed_ns == START + 305_000_000
    sample["qpos"][0] += 0.03
    assert not observe(302)
    assert tracker.confirmed_ns == 0
    assert not observe(602)
