"""策略准备使用设备替身；不连接机器人或加载跟踪权重。"""

import sys
from concurrent.futures import Future
from multiprocessing import get_context
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.config.sensor import CameraConfig
from dexmani_real.deployment.inference import PolicyWorker
from dexmani_real.deployment.rollout import Rollout
from dexmani_real.deployment.session import PolicySession
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.ipc.sensors import SensorChannels
from dexmani_real.robot.commands import OperationCancelled
from dexmani_real.runtime.observation import ObservationNeeds


def test_invalid_raw_task_label_stops_before_device_setup(tmp_path, monkeypatch):
    model = Mock(info=SimpleNamespace(task_name=' ', observation_fields=()))
    monkeypatch.setitem(sys.modules, 'dexmani_policy.deployment', SimpleNamespace(load_policy=lambda *a, **kw: model))
    session = PolicySession(RealConfig(), 'model.pt', record_raw=True, output_root=tmp_path)
    session.keyboard = Mock()
    session.start_devices = Mock()

    assert session.run() == 1
    assert len(session.errors) == 1 and 'task_label' in session.errors[0]['message']
    session.start_devices.assert_not_called()
    model.close.assert_called_once()
    assert session.robot is None and not any(tmp_path.iterdir())


@pytest.fixture
def preparation(state, monkeypatch, request):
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
        assert rollout.scheduler.started_ns is None
        assert rollout.recording.recorder is None

    model.warmup = warmup
    robot = SimpleNamespace(
        stop=lambda: events.append('stop'),
        service_feedback=lambda: events.append('feedback'),
        prepare_streaming=lambda *a, **kw: events.append('streaming'),
        check_health=lambda: None,
    )
    execution = ExecutionConfig(control_dt_s=.0625, action_steps=2, mode=getattr(request, "param", "sync"))
    rollout = Rollout(
        state, RealConfig(execution=execution), SimpleNamespace(n_obs_steps=3, future_steps=4),
        episode_cancel_epoch=state.motion.cancel_epoch, robot=robot, sensors=None, action_mapper=None, model=model,
        observations=SimpleNamespace(needs=ObservationNeeds(), project=lambda row: {'joint_state': row}),
        max_duration_s=None, index=1, output_dir=None, record_raw=False, effective_parameters={},
    )
    rollout._request_hoi = lambda index: events.append(('hoi', index))
    row = np.arange(19, dtype=np.float32)

    def observe(poll, **kwargs):
        events.append(('observation', kwargs))
        return row

    rollout.start_observation = observe
    return rollout, events, clock


@pytest.mark.parametrize('needs', [
    ObservationNeeds(camera_fields=('rgb',)),
    ObservationNeeds(point_cloud=True),
    ObservationNeeds(point_cloud=True, camera_fields=('rgb',), required_tactile=('aggregate',)),
    ObservationNeeds(hoi=True),
])
@pytest.mark.parametrize('preparation', ['sync', 'rtc'], indirect=True)
def test_prepare_warms_once_and_rechecks_observation(preparation, needs):
    rollout, events, _ = preparation
    rollout.observations.needs = needs
    mode = rollout.runtime.execution.mode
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
    assert rollout.scheduler.started_ns > 0
    rollout.scheduler.started_ns = None
    events.clear()
    rollout.prepare(lambda: None)
    assert not any(isinstance(e, tuple) and e[0] == 'warmup' for e in events)
    assert next(e[1] for e in events if isinstance(e, tuple) and e[0] == 'observation')['warmup_payloads'] is False


@pytest.mark.parametrize('failure', ['exception', 'timeout', 'cancel'])
def test_failed_warmup_never_starts_motion_or_marks_ready(preparation, failure):
    rollout, events, clock = preparation
    future = Future()
    if failure == 'exception':
        future.set_exception(RuntimeError('inference failed'))
    rollout.model.poll = lambda: future if future.done() else None

    def poll_operator():
        if any(isinstance(e, tuple) and e[0] == 'warmup' for e in events):
            if failure == 'timeout':
                clock.now += 121
            elif failure == 'cancel':
                rollout.runtime_state.motion.request_stop()

    expected = {'exception': RuntimeError, 'timeout': TimeoutError, 'cancel': OperationCancelled}
    with pytest.raises(expected[failure]):
        rollout.prepare(poll_operator)
    assert not rollout.model.warmed_up
    assert rollout.scheduler.started_ns is None
    assert rollout.recording.recorder is None
    assert 'streaming' not in events


def test_policy_worker_first_prediction_still_resets_episode():
    events = []
    runtime = SimpleNamespace(
        info=SimpleNamespace(n_obs_steps=1, observation_fields=()),
        warmup=lambda obs, **kw: events.append('warmup'),
        reset_episode=lambda: events.append('reset'),
        predict=lambda obs, **kw: events.append('predict'),
        close=lambda: events.append('close'),
    )
    worker = PolicyWorker(lambda: runtime, build_observation=lambda rows: rows)
    try:
        worker.load()
        worker.future.result(timeout=5)
        worker.poll()
        worker.warmup(({},))
        worker.future.result(timeout=5)
        worker.poll()
        worker.predict(({},), reset_episode=True)
        worker.future.result(timeout=5)
        worker.poll()
        assert events == ['warmup', 'reset', 'predict']
    finally:
        worker.close().result(timeout=5)


def test_recording_starts_after_warmup_and_before_fresh_admission(preparation, monkeypatch, tmp_path):
    import dexmani_real.deployment.rollout as module

    rollout, events, _ = preparation
    rollout.record_raw = True
    rollout.output_dir = tmp_path
    rollout.camera_snapshot = CameraSnapshot('cam', CameraIntrinsics(8, 6, 5, 5, 4, 3, 'none', (0,) * 5), .001, None)
    rollout.effective_parameters = {'seed': 7}
    rollout.policy_info.task_name = 'test'
    rollout.robot.hand = Mock()

    class Recorder:
        def __init__(self, data_dir, *, control_hz, hand):
            assert rollout.model.warmed_up
            assert rollout.scheduler.started_ns is None
            assert data_dir == tmp_path and control_hz == 16 and hand is rollout.robot.hand
            events.append('recorder')

        def start(self, **kwargs):
            assert rollout.recording.recorder is self
            assert kwargs == {
                'task_label': 'test', 'collection_source': 'policy_rollout', 'episode_index': 1,
                'camera_snapshot': rollout.camera_snapshot, 'effective_parameters': {'seed': 7},
            }
            events.append('recording')

    monkeypatch.setattr(module, 'EpisodeRecorder', Recorder)
    rollout.prepare(lambda: None)
    position = events.index('recording')
    assert events[position + 1][0] == 'observation'
    assert 'after_ns' in events[position + 1][1]
    assert events.index('streaming') > position
    assert rollout.scheduler.started_ns > 0


@pytest.mark.parametrize('camera_fields', [(), ('rgb',)])
def test_prepare_reads_only_model_payloads_with_shared_recording_camera(camera_fields, state):
    channels = SensorChannels(get_context('spawn'), camera=CameraConfig(width=16, height=16))
    channels.camera_ring.write(
        timestamp_ns=1, rgb=np.zeros((16, 16, 3), np.uint8), depth=np.ones((16, 16), np.uint16),
    )
    robot = SimpleNamespace(
        read_state=lambda: SimpleNamespace(arm=None, hand=None),
        hand_config=SimpleNamespace(tactile_max_age_s=.25),
    )
    rollout = Rollout(
        state, RealConfig(execution=ExecutionConfig(control_dt_s=.05)), SimpleNamespace(n_obs_steps=1, future_steps=4),
        episode_cancel_epoch=state.motion.cancel_epoch, robot=robot, sensors=SimpleNamespace(channels=channels),
        observations=SimpleNamespace(needs=ObservationNeeds(camera_fields=camera_fields)),
        action_mapper=None, model=None, max_duration_s=None, index=1, output_dir=None,
        record_raw=True, effective_parameters={},
    )

    _, preparing = rollout.read_observations(include_raw_payloads=False)
    assert set(preparing.camera) == {'timestamp_ns', 'ring_sequence', *camera_fields}
    _, recording = rollout.read_observations()
    assert set(recording.camera) == {'timestamp_ns', 'ring_sequence', 'rgb', 'depth'}


@pytest.mark.parametrize("fields", [("joint_state",), ("rgb", "joint_state"), ("point_cloud",), ("hand_pointcloud",)])
def test_policy_prepares_without_hoi_assets(fields, monkeypatch):
    from dataclasses import dataclass, field

    @dataclass
    class Checkpoint:
        observation_fields: tuple = fields
        action_mode: str = "joint"
        control_action_dim: int = 19
        n_action_steps: int = 4
        future_steps: int = 8
        control_dt_s: float = .05
        checkpoint_path: str = "synthetic.pt"
        inference_steps: int = 1
        weights: str = "test"
        data_processing: dict = field(default_factory=dict)

    model = Mock(info=Checkpoint())
    model.agent.normalization_dims = {"point_cloud": 6, "hand_pointcloud": 3}
    monkeypatch.setitem(sys.modules, "dexmani_policy.deployment",
                        SimpleNamespace(load_policy=lambda *args, **kwargs: model))
    monkeypatch.setitem(sys.modules, "cordvip_geometry", None)
    session = PolicySession(RealConfig(), "synthetic.pt")
    session.keyboard = Mock()
    try:
        session.prepare_resources()
        assert not session.observations.needs.hoi
        assert session.robot.arm is None and session.robot.hand is None
        if "rgb" in fields or "point_cloud" in fields:
            assert (session.sensors.channels.pointcloud_ring is not None) == ("point_cloud" in fields)
            assert session.sensors.channels.camera_ring is not None
            assert session.sensors.channels.hoi_ring is None
        else:
            assert session.sensors.channels is None
    finally:
        if session.model is not None:
            session.model.close().result(timeout=3)


@pytest.mark.parametrize("key", ["s", "d", "q", "esc"])
def test_final_admission_observes_stop_during_last_observation(preparation, key):
    rollout, _, _ = preparation
    state = rollout.runtime_state
    epoch = rollout.episode_cancel_epoch
    assert state.begin_trial(epoch)
    assert state.motion.stop_signal.is_set()
    rollout.robot.prepare_streaming = lambda *a, **kw: state.motion.stop_signal.clear()
    read = rollout.start_observation

    def observe(poll, **kwargs):
        if not state.motion.stop_signal.is_set():
            {"s": state.motion.request_stop, "d": state.request_discard,
             "q": state.motion.request_quit, "esc": state.motion.request_emergency_stop}[key]()
        return read(poll, **kwargs)

    rollout.start_observation = observe
    with pytest.raises(OperationCancelled, match="final admission"):
        rollout.prepare(lambda: None)
    assert rollout.scheduler.started_ns is None and rollout.result.started_utc is None
    assert state.motion.stop_signal.is_set()
    assert state.freeze_trial() == (key == "d")


def test_zero_monotonic_origin_starts_duration_budget(preparation):
    rollout, _, clock = preparation
    clock.now = 0.0
    rollout.max_duration_ns = 250_000_000
    rollout.prepare(lambda: None)
    assert rollout.scheduler.started_ns == 0
    assert not rollout.duration_expired()
    clock.now = .25
    assert rollout.duration_expired()
    assert rollout.result.duration_s == .25
    assert rollout.result.termination_reason == "duration_complete"


def test_processing_notes_distinguish_calibration_distribution_and_missing():
    from dexmani_real.deployment.preflight import processing_notes
    from dexmani_real.perception.pointcloud import pointcloud_metadata

    info = SimpleNamespace(observation_fields=("point_cloud", "hand_pointcloud"), data_processing=None)
    config = RealConfig()
    actual = pointcloud_metadata(info.observation_fields, config.pointcloud, config.hand_pointcloud, (0, 0, 1, 0))
    assert all("无法确认" in line for line in processing_notes(info, actual))
    info.data_processing = {"point_cloud": {**actual["point_cloud"], "table_plane_abcd": [0, 0, 1, .01],
                                            "config": {**actual["point_cloud"]["config"], "num_points": 16}}}
    notes = processing_notes(info, actual)
    assert any("num_points" in line and "观测分布" in line for line in notes)
    assert any("table_plane_abcd" in line and "现场标定" in line for line in notes)
    assert any("hand_pointcloud" in line and "无法确认" in line for line in notes)


@pytest.mark.parametrize(("field", "channels", "processing", "message"), [
    ("hand_pointcloud", 6, None, "requires 6 channels"),
    ("point_cloud", 3, {"point_cloud": {"xyz_unit": "cm"}}, "checkpoint=cm, Real=m"),
])
def test_incompatible_cloud_model_stops_before_devices(monkeypatch, field, channels, processing, message):
    model = Mock(info=SimpleNamespace(observation_fields=(field,), data_processing=processing))
    model.agent.normalization_dims = {field: channels}
    monkeypatch.setitem(sys.modules, "dexmani_policy.deployment", SimpleNamespace(load_policy=lambda *a, **kw: model))
    session = PolicySession(RealConfig(), "unused.pt")
    session.keyboard = Mock()
    session.start_devices = Mock()
    assert session.run() == 1
    [failure] = session.errors
    assert message in failure["message"]
    session.start_devices.assert_not_called()
    model.close.assert_called_once()


@pytest.mark.parametrize("hoi", [False, True], ids=["scene", "hoi"])
def test_recorded_camera_can_be_newer_than_paired_model_rgb(hoi, state):
    from dexmani_real.data.raw import TIMING_ROW_DTYPE, encode_timing_row
    from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
    from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE

    channels = SensorChannels(get_context("spawn"), camera=CameraConfig(width=16, height=16),
                              pointcloud_num_points=None if hoi else 4, hoi=hoi, include_derived_rgb=True)
    rgb = np.full((16, 16, 3), 11, np.uint8)
    depth = np.ones((16, 16), np.uint16)
    channels.camera_ring.write(rgb=rgb, depth=depth, timestamp_ns=100)
    packet = {'timestamp_ns': 100, 'source_camera_sequence': 1, 'rgb': rgb}
    if hoi:
        channels.hoi_request.write(episode_id=1, after_sequence=0, after_ns=0)
        channels.hoi_ring.write(**packet, episode_id=1, object_pointcloud=np.ones((1024, 3)))
    else:
        channels.pointcloud_ring.write(**packet, point_cloud=np.ones((4, 6)))
    channels.camera_ring.write(rgb=rgb+1, depth=depth+1, timestamp_ns=200)
    config = RealConfig(execution=ExecutionConfig(control_dt_s=.05, action_steps=1))
    feedback = SimpleNamespace(arm=np.zeros(1, ARM_STATE_DTYPE), hand=np.zeros(1, HAND_STATE_DTYPE))
    robot = SimpleNamespace(read_state=Mock(return_value=feedback), hand_config=config.hand)
    needs = ObservationNeeds(camera_fields=("rgb",), hoi=hoi, point_cloud=not hoi)
    rollout = Rollout(state, config, SimpleNamespace(n_obs_steps=1, future_steps=4),
                      episode_cancel_epoch=0, robot=robot, sensors=SimpleNamespace(channels=channels),
                      observations=SimpleNamespace(needs=needs), action_mapper=None, model=None,
                      max_duration_s=None, index=1, output_dir=None, record_raw=True, effective_parameters={})
    model, raw = rollout.read_observations()
    robot.read_state.assert_called_once()
    assert model.arm is raw.arm and model.camera["ring_sequence"] == 1
    assert model.camera["timestamp_ns"] == 100
    assert np.all((model.hoi["object_pointcloud"] if hoi else model.point_cloud) == 1)
    np.testing.assert_array_equal(model.camera["rgb"], rgb)
    np.testing.assert_array_equal(raw.camera["rgb"], rgb+1)
    timing = np.array(encode_timing_row(raw), dtype=TIMING_ROW_DTYPE)
    assert timing["camera_sequence"] == 2 and timing["camera_ns"] == 200


@pytest.mark.parametrize("train_removes,live_removes", [(False, True), (True, False), (False, False)])
def test_only_active_table_processing_is_compared(train_removes, live_removes):
    from dexmani_real.config.perception import HandCloudConfig, PointCloudConfig
    from dexmani_real.deployment.preflight import processing_notes
    from dexmani_real.perception.pointcloud import pointcloud_metadata

    fields = ("point_cloud",)
    hand = HandCloudConfig()
    training = pointcloud_metadata(fields, PointCloudConfig(remove_table=train_removes, table_margin_m=.05),
                                   hand, (0, 0, 1, -.1))
    actual = pointcloud_metadata(fields, PointCloudConfig(remove_table=live_removes), hand, (0, 0, 1, 0))
    notes = processing_notes(SimpleNamespace(observation_fields=fields, data_processing=training), actual)
    assert len(notes) == int(train_removes != live_removes)
    assert all("remove_table" in note for note in notes)
