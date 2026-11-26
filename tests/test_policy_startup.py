"""策略准备使用设备替身；不连接机器人或加载跟踪权重。"""

from concurrent.futures import Future
from multiprocessing import get_context
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.sensor import CameraConfig
from dexmani_real.deployment.inference import PolicyWorker
from dexmani_real.deployment.rollout import Rollout
from dexmani_real.ipc.sensors import SensorChannels
from dexmani_real.robot.commands import OperationCancelled
from dexmani_real.runtime.observation import ObservationNeeds


@pytest.fixture
def preparation(monkeypatch):
    import dexmani_real.deployment.rollout as module

    events = []
    clock = SimpleNamespace(now=1.)
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock.now)
    monkeypatch.setattr(module.time, 'monotonic_ns', lambda: int(clock.now * 1e9))
    monkeypatch.setattr(module.time, 'sleep', lambda dt: None)
    future = Future()
    future.set_result(None)
    model = SimpleNamespace(warmed_up=False, poll=lambda: future)

    def warmup(rows, **kwargs):
        events.append(('warmup', rows, kwargs))
        assert rollout.started_ns == 0
        assert rollout.recorder is None

    model.warmup = warmup
    rollout = Rollout.__new__(Rollout)
    rollout.model = model
    rollout.runtime_state = SimpleNamespace(
        motion_lock=Lock(), cancel_epoch=1, requests_allow_motion=lambda: True,
        stop_signal=SimpleNamespace(is_set=lambda: False),
    )
    rollout.episode_cancel_epoch = 1
    rollout.robot = SimpleNamespace(
        stop=lambda: events.append('stop'),
        service_feedback=lambda: events.append('feedback'),
        prepare_streaming=lambda *a, **kw: events.append('streaming'),
        check=lambda: None,
    )
    rollout.observations = SimpleNamespace(
        needs=ObservationNeeds(), project=lambda row: {'joint_state': row},
    )
    rollout.policy_info = SimpleNamespace(n_obs_steps=3)
    rollout.execution = ExecutionConfig(control_dt_s=.0625)
    rollout.result = SimpleNamespace(index=1, started_utc=None)
    rollout.record_raw = False
    rollout.started_ns = 0
    rollout.recorder = None
    rollout._request_hoi = lambda index: events.append(('hoi', index))
    row = np.arange(19, dtype=np.float32)

    def observe(poll, **kwargs):
        events.append(('observation', kwargs))
        return row

    rollout.start_observation = observe
    return rollout, events, future, clock


@pytest.mark.parametrize('needs', [
    ObservationNeeds(camera_fields=('rgb',)),
    ObservationNeeds(point_cloud=True),
    ObservationNeeds(point_cloud=True, camera_fields=('rgb',), required_tactile=('aggregate',)),
    ObservationNeeds(hoi=True),
])
@pytest.mark.parametrize('mode', ['sync', 'rtc'])
def test_prepare_warms_once_and_rechecks_observation(preparation, needs, mode):
    rollout, events, _, _ = preparation
    rollout.observations.needs = needs
    rollout.execution = ExecutionConfig(control_dt_s=.0625, mode=mode)
    rollout.prepare(lambda: None)
    assert rollout.model.warmed_up
    warmup = next(e for e in events if isinstance(e, tuple) and e[0] == 'warmup')
    assert len(warmup[1]) == 3
    np.testing.assert_array_equal(warmup[1][0]['joint_state'], np.arange(19))
    assert warmup[2] == ({'rtc_delay': 1, 'rtc_guidance_cap': 10.} if mode == 'rtc' else {})
    observations = [e[1] for e in events if isinstance(e, tuple) and e[0] == 'observation']
    assert observations == [{'initial_hoi': needs.hoi, 'warmup_payloads': True}, {}]
    assert events.index('streaming') > next(i for i,e in enumerate(events) if e is warmup)
    assert events[-1][0] == 'observation'
    assert rollout.started_ns > 0
    rollout.started_ns = 0
    events.clear()
    rollout.prepare(lambda: None)
    assert not any(isinstance(e, tuple) and e[0] == 'warmup' for e in events)
    assert next(e[1] for e in events if isinstance(e, tuple) and e[0] == 'observation')['warmup_payloads'] is False


@pytest.mark.parametrize('failure', ['exception', 'timeout', 'cancel'])
def test_failed_warmup_never_starts_motion_or_marks_ready(preparation, failure):
    rollout, events, _, clock = preparation
    future = Future()
    if failure == 'exception':
        future.set_exception(RuntimeError('inference failed'))
    rollout.model.poll = lambda: future if future.done() else None

    def poll_operator():
        if any(isinstance(e, tuple) and e[0] == 'warmup' for e in events):
            if failure == 'timeout':
                clock.now += 121
            elif failure == 'cancel':
                rollout.runtime_state.cancel_epoch += 1

    expected = {'exception': RuntimeError, 'timeout': TimeoutError, 'cancel': OperationCancelled}
    with pytest.raises(expected[failure]):
        rollout.prepare(poll_operator)
    assert not rollout.model.warmed_up
    assert rollout.started_ns == 0
    assert rollout.recorder is None
    assert 'streaming' not in events


def test_policy_worker_first_prediction_still_resets_episode():
    events = []
    runtime = SimpleNamespace(
        warmup=lambda obs, **kw: events.append('warmup'),
        reset_episode=lambda: events.append('reset'),
        predict=lambda obs, **kw: events.append('predict'),
        close=lambda: events.append('close'),
    )
    worker = PolicyWorker(lambda: runtime, build_observation=lambda rows: rows)
    worker.model = runtime
    try:
        worker.warmup(({},))
        worker.future.result(timeout=5)
        worker.poll()
        worker.predict(({},), reset_episode=True)
        worker.future.result(timeout=5)
        worker.poll()
        assert events == ['warmup', 'reset', 'predict']
    finally:
        worker.close().result(timeout=5)


def test_recording_starts_after_warmup_and_before_fresh_admission(preparation, monkeypatch):
    import dexmani_real.deployment.rollout as module

    rollout, events, _, _ = preparation
    rollout.record_raw = True
    rollout.output_dir = None
    rollout.camera_snapshot = None
    rollout.effective_parameters = {}
    rollout.policy_info.task_name = 'test'
    rollout.robot.hand = SimpleNamespace(
        crc_counts={}, tactile_reset_metadata={}, tactile_calibration_metadata={},
    )

    class Recorder:
        def __init__(self, *args, **kwargs):
            assert rollout.model.warmed_up
            assert rollout.started_ns == 0
            events.append('recorder')

        def start(self, **kwargs):
            events.append('recording')

    monkeypatch.setattr(module, 'EpisodeRecorder', Recorder)
    monkeypatch.setattr(module, 'episode_recording_metadata', lambda *a, **kw: {})
    rollout.prepare(lambda: None)
    position = events.index('recording')
    assert events[position + 1][0] == 'observation'
    assert 'after_ns' in events[position + 1][1]
    assert events.index('streaming') > position
    assert rollout.started_ns > 0


@pytest.mark.parametrize('camera_fields', [(), ('rgb',)])
def test_prepare_reads_only_model_payloads_with_shared_recording_camera(camera_fields):
    channels = SensorChannels(get_context('spawn'), camera=CameraConfig(width=16, height=16))
    channels.camera_ring.write(
        timestamp_ns=1, rgb=np.zeros((16, 16, 3), np.uint8), depth=np.ones((16, 16), np.uint16),
    )
    rollout = Rollout.__new__(Rollout)
    rollout.record_raw = True
    rollout.read_raw_camera = False
    rollout.observations = SimpleNamespace(needs=ObservationNeeds(camera_fields=camera_fields))
    rollout.sensors = SimpleNamespace(channels=channels)
    rollout.robot = SimpleNamespace(
        read_state=lambda: SimpleNamespace(arm=None, hand=None),
        hand_config=SimpleNamespace(tactile_max_age_s=.25),
    )

    _, preparing = rollout.read_observations(include_raw_payloads=False)
    assert set(preparing.camera) == {'timestamp_ns', 'ring_sequence', *camera_fields}
    _, recording = rollout.read_observations()
    assert set(recording.camera) == {'timestamp_ns', 'ring_sequence', 'rgb', 'depth'}
