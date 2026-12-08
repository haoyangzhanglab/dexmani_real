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
    assert first.selected[0] == 1
    assert first.request.prefix is None and first.request.handoff_slot == 4
    s.accept_request(first.request)
    s.receive(np.arange(100, 108), s.started_ns + s.dt_ns)
    assert [tick(s, i).selected[0] for i in (2, 3, 4)] == [2, 3, 103]


def test_initial_async_request_keeps_observation_slot_after_slow_projection():
    s = scheduler("async")
    s.advance(s.started_ns)
    ready_ns = s.started_ns + s.dt_ns
    request = s.select(ready_ns).request
    assert request.slot == 0 and request.deadline_ns == s.started_ns + 8 * s.dt_ns
    s.accept_request(request)
    s.receive(np.arange(8), ready_ns)
    assert tick(s, 2).selected[0] == 2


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
    assert tick(s, 1).selected[0] == 0
    s.commit()
    second = tick(s, 2)
    np.testing.assert_array_equal(second.request.prefix, np.arange(1, 8))
    assert second.request.request_cursor == 1 and second.request.delay_steps == 2
    s.accept_request(second.request)
    s.commit()
    assert tick(s, 5).selected[0] == 2
    s.commit()
    waiting = tick(s, 6)
    assert waiting.window_end is None and waiting.selected is None
    assert s.query is second.request
    s.receive(np.arange(100, 108), s.started_ns + 6 * s.dt_ns)
    assert tick(s, 7).selected[0] == 102


def test_sync_starts_next_query_only_after_the_last_commit():
    s = scheduler("sync", steps=2, prefetch=99)
    s.accept_request(tick(s, 0).request)
    s.receive(np.arange(8), s.started_ns)
    for slot, expected in [(1, 0), (4, 1)]:
        decision = tick(s, slot)
        assert decision.request is None and decision.selected[0] == expected
        s.commit()
    next_chunk = tick(s, 5)
    assert next_chunk.window_end is None and next_chunk.selected is None
    assert next_chunk.request.prefix is None and next_chunk.request.handoff_slot == 6
