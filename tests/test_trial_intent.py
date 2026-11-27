from threading import Event

from dexmani_real.runtime.state import SessionState


def test_discard_survives_stop_and_stale_admission_until_frozen():
    state = SessionState(stop_signal=Event(), emergency_signal=Event())
    epoch = state.cancel_epoch
    assert state.begin_trial(epoch)

    state.request_discard()
    state.request_stop()
    state.request_emergency_stop()

    assert state.stop_signal.is_set()
    assert not state.begin_trial(epoch)
    assert state.freeze_trial()
    state.request_discard()
    assert state.freeze_trial()


def test_discard_outside_trial_stops_motion_and_does_not_leak():
    state = SessionState(stop_signal=Event(), emergency_signal=Event())
    assert state.begin_trial(state.cancel_epoch)
    assert not state.freeze_trial()

    old_start = state.cancel_epoch
    state.request_discard()

    assert state.stop_signal.is_set()
    assert not state.begin_trial(old_start)
    assert not state.freeze_trial()
    assert state.begin_trial(state.cancel_epoch)
    assert not state.freeze_trial()
