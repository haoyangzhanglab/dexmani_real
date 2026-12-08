from types import SimpleNamespace

import numpy as np
import pytest

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.deployment.preflight import resolve_deployment_config
from dexmani_real.deployment.scheduler import ActionScheduler


def scheduler(mode, *, steps=3, horizon=8, prefetch=None):
    info = SimpleNamespace(
        supports_rtc=True,
        action_mode="joint",
        control_action_dim=19,
        observation_fields=(),
        control_dt_s=0.05,
        n_action_steps=steps,
        future_steps=horizon,
    )
    runtime = RealConfig(execution=ExecutionConfig(mode=mode, prefetch_steps=prefetch))
    config = resolve_deployment_config(info, runtime)
    result = ActionScheduler(config.execution, horizon)
    result.started_ns = 1_000_000_000
    return result


def tick(s, slot):
    now = s.started_ns + s.dt_ns * slot
    assert s.advance(now) is not None
    return s.select(now)


@pytest.mark.parametrize(
    "mode,horizon,prefetch,expected",
    [
        ("async", 7, None, 3),
        ("rtc", 8, None, 1),
        ("rtc", 8, 2, 2),
    ],
)
def test_resolved_prefetch(mode, horizon, prefetch, expected):
    s = scheduler(mode, steps=horizon, horizon=horizon, prefetch=prefetch)
    assert s.prefetch_steps == expected


@pytest.mark.parametrize(
    "steps,horizon,prefetch", [(1, 1, None), (4, 4, 4), (4, 4, 0), (2, 8, 3)]
)
def test_async_requires_a_prediction_tail_and_valid_prefetch(steps, horizon, prefetch):
    with pytest.raises(ValueError, match=r"async execution\.prefetch_steps"):
        scheduler("async", steps=steps, horizon=horizon, prefetch=prefetch)


def test_async_prefetch_adopts_at_handoff_with_observation_offset():
    s = scheduler("async")
    s.accept_request(tick(s, 0).request)
    s.receive(np.arange(8), s.started_ns)
    first = tick(s, 1)
    assert first.selected.action == 1
    assert first.request.prefix is None and first.request.handoff_slot == 4
    s.accept_request(first.request)
    s.receive(np.arange(100, 108), s.started_ns + s.dt_ns)
    assert [tick(s, i).selected.action for i in (2, 3, 4)] == [2, 3, 103]


def test_initial_async_request_keeps_observation_slot_after_slow_projection():
    s = scheduler("async")
    s.advance(s.started_ns)
    ready_ns = s.started_ns + s.dt_ns
    request = s.select(ready_ns).request
    assert request.slot == 0 and request.deadline_ns == s.started_ns + 8 * s.dt_ns
    s.accept_request(request)
    s.receive(np.arange(8), ready_ns)
    assert tick(s, 2).selected.action == 2


def test_async_cannot_adopt_a_prepared_chunk_after_a_skipped_handoff():
    s = scheduler("async")
    s.accept_request(tick(s, 0).request)
    s.receive(np.arange(8), s.started_ns)
    s.accept_request(tick(s, 1).request)
    s.receive(np.arange(100, 108), s.started_ns + s.dt_ns)
    decision = tick(s, 5)
    assert (
        decision.window_end == "async_starved"
        and decision.selected is None
        and decision.request is None
    )


def test_rtc_prefix_offset_counts_submissions_through_a_skip():
    s = scheduler("rtc", prefetch=2)
    s.accept_request(tick(s, 0).request)
    s.receive(np.arange(8), s.started_ns)
    first = tick(s, 1).selected
    assert first.action == 0
    s.commit(first.arm_expires_ns)
    second = tick(s, 2)
    np.testing.assert_array_equal(second.request.prefix, np.arange(1, 8))
    assert second.request.request_cursor == 1 and second.request.delay_steps == 2
    s.accept_request(second.request)
    s.commit(second.selected.arm_expires_ns)
    third = tick(s, 5).selected
    assert third.action == 2
    s.commit(third.arm_expires_ns)
    waiting = tick(s, 6)
    assert waiting.window_end is None and waiting.selected is None
    assert s.query is second.request
    s.receive(np.arange(100, 108), s.started_ns + 6 * s.dt_ns)
    assert tick(s, 7).selected.action == 102


def test_sync_starts_next_query_only_after_the_last_commit():
    s = scheduler("sync", steps=2, prefetch=99)
    s.accept_request(tick(s, 0).request)
    s.receive(np.arange(8), s.started_ns)
    for slot, expected in [(1, 0), (4, 1)]:
        decision = tick(s, slot)
        assert decision.request is None and decision.selected.action == expected
        s.commit(decision.selected.arm_expires_ns)
    next_chunk = tick(s, 5)
    assert next_chunk.window_end is None and next_chunk.selected is None
    assert next_chunk.request.prefix is None and next_chunk.request.handoff_slot == 6


@pytest.mark.parametrize("first_slot", [1, 3])
def test_sync_full_window_starts_at_adoption(first_slot):
    s = scheduler("sync", steps=8)
    request = tick(s, 0).request
    s.accept_request(request)
    s.receive(np.arange(8), s.started_ns + first_slot * s.dt_ns - 1)
    for index in range(8):
        decision = tick(s, first_slot + index)
        assert decision.request is None
        assert decision.selected.action == index
        assert decision.selected.submit_by_ns == s.started_ns + (first_slot + 8) * s.dt_ns
        s.commit(decision.selected.arm_expires_ns)
    assert tick(s, first_slot + 8).request is not None


@pytest.mark.parametrize("finish_offset", [-1, 0, 1])
def test_sync_prediction_requires_timely_completion_and_adoption(finish_offset):
    s = scheduler("sync")
    request = tick(s, 0).request
    s.accept_request(request)
    s.receive(np.arange(8), request.deadline_ns + finish_offset)
    assert (request.result is None) == (finish_offset >= 0)
    decision = tick(s, 9)
    assert decision.selected is None and decision.window_end == "prediction_expired"


def test_sync_skipped_slots_do_not_extend_execution():
    s = scheduler("sync", steps=8)
    s.accept_request(tick(s, 0).request)
    s.receive(np.arange(8), s.started_ns + 2 * s.dt_ns)
    first = tick(s, 3).selected
    assert first.action == 0
    s.commit(first.arm_expires_ns)
    second = tick(s, 10).selected
    assert second.action == 1
    s.commit(second.arm_expires_ns)
    assert tick(s, 11).window_end == "prediction_expired"


def test_sync_slow_projection_adopts_in_current_slot_only_once():
    s = scheduler("sync", steps=8)
    s.accept_request(tick(s, 0).request)
    s.receive(np.arange(8), s.started_ns + s.dt_ns)
    s.advance(s.started_ns + s.dt_ns)
    crossed = s.started_ns + 3 * s.dt_ns
    assert s.select(crossed).selected is None
    selected = tick(s, 3).selected
    assert selected.action == 0 and selected.submit_by_ns == crossed + 8 * s.dt_ns
    s.commit(selected.arm_expires_ns)
    assert tick(s, 4).selected.action == 1
