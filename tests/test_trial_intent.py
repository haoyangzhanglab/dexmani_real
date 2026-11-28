def test_discard_survives_stop_and_stale_admission_until_frozen(state):
    epoch = state.motion.cancel_epoch
    assert state.begin_trial(epoch)

    state.request_discard()
    state.motion.request_stop()
    state.motion.request_emergency_stop()

    assert state.motion.stop_signal.is_set()
    assert not state.begin_trial(epoch)
    assert state.freeze_trial()
    state.request_discard()
    assert state.freeze_trial()


def test_discard_outside_trial_stops_motion_and_does_not_leak(state):
    assert state.begin_trial(state.motion.cancel_epoch)
    assert not state.freeze_trial()

    old_start = state.motion.cancel_epoch
    state.request_discard()

    assert state.motion.stop_signal.is_set()
    assert not state.begin_trial(old_start)
    assert not state.freeze_trial()
    assert state.begin_trial(state.motion.cancel_epoch)
    assert not state.freeze_trial()
