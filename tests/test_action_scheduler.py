"""Drive the scheduling clock and acknowledge only fully submitted actions."""

import numpy as np
import pytest

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.deployment.scheduler import ActionScheduler


def scheduler(mode):
    config = ExecutionConfig(control_dt_s=1e-6, action_steps=3, prefetch_steps=2, mode=mode)
    result = ActionScheduler(config, future_steps=6)
    result.started_ns = 10_000
    return result


@pytest.mark.parametrize("mode,requests,actions", [
    ("sync", [(0, 7), (5, 12)], [None, 100, 101, 102, None, 200]),
    ("async", [(0, 6), (2, 8), (5, 11)], [None, 101, 102, 202, 203, 204]),
    ("rtc", [(0, 7), (2, 8), (6, 12)], [None, 100, 101, 102, 202, 203]),
])
def test_request_and_commit_trace(mode, requests, actions):
    schedule = scheduler(mode)
    observed_requests = []
    observed_actions = []
    deadlines = {}
    response = None
    for slot in (0, 1, 2, 4, 5, 6):
        now = schedule.started_ns + slot * schedule.dt_ns
        assert schedule.advance(now) == int(slot == 4)
        assert schedule.last_slot == slot
        assert schedule.advance(now) is None
        if response is not None:
            schedule.receive(response)
            response = None
        decision = schedule.select(now)
        assert decision.stop_reason is None
        request = decision.request
        if request is not None:
            assert schedule.query is None
            assert schedule.reset_pending == (slot == 0)
            observed_requests.append((slot, (request.deadline_ns - schedule.started_ns) // schedule.dt_ns))
            batch = len(observed_requests)
            deadlines[batch] = request.deadline_ns
            response = (100 * batch + np.arange(6))[:, None]
            if mode == "rtc" and slot == 2:
                assert request.request_cursor == 1
                np.testing.assert_array_equal(request.prefix[:, 0], np.arange(101, 106))
            schedule.accept_request(request)
        if decision.selected is None:
            observed_actions.append(None)
        else:
            row, deadline_ns = decision.selected
            plan = schedule.plan
            value = int(row[0])
            assert deadline_ns == deadlines[value // 100]
            observed_actions.append(value)
            cursor = plan.cursor
            # Selection alone leaves this action available.
            again, _ = schedule.select(now).selected
            np.testing.assert_array_equal(again, row)
            schedule.commit()
            assert plan.cursor == cursor + int(mode != "async")
    assert observed_requests == requests
    assert observed_actions == actions


def test_wait_until_original_deadline_and_clear_inflight_prediction():
    schedule = scheduler("async")
    now = schedule.started_ns
    schedule.advance(now)
    request = schedule.select(now).request
    schedule.accept_request(request)
    assert schedule.advance(request.deadline_ns - 1) == 4
    waiting = schedule.select(request.deadline_ns - 1)
    assert waiting.selected is waiting.request is waiting.stop_reason is None
    schedule.receive(np.ones((6, 1)))
    assert schedule.advance(request.deadline_ns) == 0
    assert schedule.select(request.deadline_ns).stop_reason == "prediction_expired"
    schedule.clear()
    schedule.receive(np.zeros((6, 1)))
    assert schedule.query is schedule.plan is None and schedule.reset_pending
    assert schedule.next_step_ns == request.deadline_ns + schedule.dt_ns


def test_skipping_past_async_prefetch_window_exhausts_plan():
    schedule = scheduler("async")
    now = schedule.started_ns
    schedule.advance(now)
    schedule.accept_request(schedule.select(now).request)
    schedule.receive(np.ones((6, 1)))
    schedule.advance(now + schedule.dt_ns)
    assert schedule.select(now + schedule.dt_ns).selected is not None
    schedule.advance(now + 4 * schedule.dt_ns)
    assert schedule.select(now + 4 * schedule.dt_ns).stop_reason == "prediction exhausted"
