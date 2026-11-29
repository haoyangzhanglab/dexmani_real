"""验证服务故障、急停与资源收尾；不启动设备或全局键盘监听。"""

import json
import signal
import time
from concurrent.futures import Future
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.data.recorder import RecordingCompletion
from dexmani_real.deployment.rollout import Rollout
from dexmani_real.deployment.session import PolicySession
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.robot.commands import OperationCancelled, RobotCommand, RobotError
from dexmani_real.robot.system import RobotState
from dexmani_real.robot.xarm7.process import ArmProcess
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.keyboard import Keyboard
from dexmani_real.runtime.lifecycle import (
    BackgroundShutdownTimeout,
    SensorWorkers,
    TrialRecording,
    close_runtime,
)
from dexmani_real.runtime.observation import ObservationNeeds, read_observation
from dexmani_real.runtime.state import INITIAL_STATE_TIMEOUT_S, RunEndReason
from dexmani_real.teleop.loop import TeleopLoop


@pytest.fixture
def keyboard(state):
    keys = Keyboard(motion=state.motion)
    keys.active = True
    keys.listener = Mock(ident=None)
    keys.listener.is_alive.return_value = True
    keys.listener.stop.side_effect = lambda: setattr(keys.listener.is_alive, "return_value", False)
    return keys


@pytest.fixture
def robot(connected_robot, keyboard):
    session = PolicySession(RealConfig(), "unused")
    session.keyboard = keyboard
    connected_robot.check_services = session.check_services
    return connected_robot, session.sensors


def test_successful_service_checks_allow_submission(robot, mailbox, clock):
    device, _ = robot
    command = RobotCommand(arm_hold=True)
    deadline = clock.now + 1_000
    assert device.send_action(command, expires_ns=deadline) == clock.now
    goal = mailbox.take_goal()
    assert goal["hold"] and goal["expires_ns"] == deadline


@pytest.mark.parametrize("source", ["keyboard", "camera", "hoi"])
def test_service_failure_stops_before_submission(robot, keyboard, state, clock, source):
    device, sensors = robot
    keyboard.held_keys.add("w")
    if source == "keyboard":
        keyboard.listener.is_alive.return_value = False
        message = "keyboard listener unavailable"
    else:
        process = Mock(exitcode=1)
        process.name = source
        sensors.processes.append(process)
        message = f"sensor worker {source} exited: exitcode=1"

    with pytest.raises(RobotError, match=message):
        device.send_action(RobotCommand(arm_hold=True), expires_ns=clock.now + 1_000)

    device.arm.submit.assert_not_called()
    assert state.motion.stop_signal.is_set()
    if source == "keyboard":
        assert state.motion.estop_request
        assert not keyboard.snapshot()
        assert list(keyboard.events) == ["esc"]


def test_listener_failure_prevents_arm_process_start(state, keyboard):
    keyboard.listener.is_alive.return_value = False
    arm = ArmProcess(RealConfig().arm, motion=state.motion)
    arm.ctx = Mock()
    try:
        with pytest.raises(RobotError, match="keyboard listener unavailable"):
            arm.connect(check_services=keyboard.check_health)
    finally:
        arm.close()

    assert state.motion.estop_request
    arm.ctx.Process.assert_not_called()


@pytest.mark.parametrize("failure,expected,message", [
    ("cancel", OperationCancelled, "startup cancelled"),
    ("timeout", RuntimeError, "failed to become ready"),
    ("exit", RobotError, "camera exited: exitcode=1"),
])
def test_camera_start_requires_first_frame_and_keeps_worker_for_cleanup(failure, expected, message, monkeypatch):
    from dexmani_real.runtime import lifecycle

    sensors = SensorWorkers(SimpleNamespace(camera_ring=SimpleNamespace(latest_sequence=0)))
    ctx = Mock()
    process = ctx.Process.return_value
    process.name, process.exitcode = "camera", None
    may_start = Mock(side_effect=[True, failure != "cancel"])
    monkeypatch.setattr(lifecycle, "CAMERA_READY_TIMEOUT_S", 0)
    if failure == "exit":
        process.start.side_effect = lambda: setattr(process, "exitcode", 1)

    with pytest.raises(expected, match=message):
        sensors.start_camera(ctx, RealConfig().camera, None, may_start=may_start)

    process.start.assert_called_once_with()
    assert sensors.processes == [process]


def test_sensor_shutdown_continues_after_failure_and_retains_live_worker(state):
    sensors = SensorWorkers()
    camera, vr = Mock(pid=1, exitcode=None), Mock(pid=2, exitcode=0)
    camera.name, vr.name = "camera", "vr"
    camera.is_alive.return_value = True
    vr.is_alive.return_value = False
    failure = OSError("could not signal camera")
    camera.terminate.side_effect = failure
    sensors.processes = [camera, vr]

    with pytest.raises(OSError) as error:
        sensors.shutdown(state.motion)

    assert error.value is failure
    vr.join.assert_called_once()
    assert sensors.processes == [camera]


@pytest.mark.parametrize("field", ["camera_intrinsic", "camera_extrinsic"])
def test_static_camera_policy_releases_camera_and_reports_used_calibration(policy_session, tmp_path, field):
    session, _, _ = policy_session
    session.process_context = Mock()
    session.info.observation_fields = (field,)
    session.info.data_processing = {}
    session.observations.configure_camera = Mock()
    path = session.camera_calibration_path = tmp_path / "calibration.json"
    if field == "camera_extrinsic":
        path.write_text(json.dumps({"test-camera": {"T_base_from_camera": np.eye(4).tolist()}}))
    channels = Mock(camera_depth_scale=None)
    channels.camera_ring.latest_sequence = 0
    channels.camera_serial.value = b"test-camera"
    channels.camera_intrinsics.value = json.dumps({
        "width": 16, "height": 16, "fx": 10., "fy": 10., "ppx": 8., "ppy": 8.,
        "distortion_model": "none", "distortion_coeffs": [0.] * 5,
    }).encode()
    session.sensors = SensorWorkers(channels)
    process = session.process_context.Process.return_value
    process.exitcode = None
    process.start.side_effect = lambda: setattr(channels.camera_ring, "latest_sequence", 1)
    process.join.side_effect = lambda timeout: setattr(process, "exitcode", 0)
    process.is_alive.return_value = False

    PolicySession.start_devices(session)

    process.join.assert_called_once()
    assert not channels.is_running.value
    assert session.sensors.channels is None and not session.sensors.processes
    assert session.camera_snapshot.serial == "test-camera"
    session.observations.configure_camera.assert_called_once_with(session.camera_snapshot)
    report = yaml.safe_load((tmp_path / "run_config.yaml").read_text())
    if field == "camera_extrinsic":
        assert report["camera_calibration_path"] == str(path)
        assert report["effective_camera"]["camera_T_xarm_base_from_color"] == np.eye(4).ravel().tolist()
    else:
        assert report["camera_calibration_path"] is None
        assert "camera_T_xarm_base_from_color" not in report["effective_camera"]


def test_poll_latches_listener_failure_before_raising(state, keyboard):
    keyboard.listener.is_alive.return_value = False
    keyboard.held_keys.add("w")

    with pytest.raises(RobotError, match="keyboard listener unavailable"):
        keyboard.poll(timeout=0)

    assert state.motion.estop_request and state.motion.stop_signal.is_set()
    assert not keyboard.snapshot()
    # 故障重复检查不重复发送 Esc；关闭后仍可读取终止状态。
    with pytest.raises(RobotError):
        keyboard.check_health()
    assert list(keyboard.events) == ["esc"]
    keyboard.stop()
    assert keyboard.poll(timeout=0) == ([], True)


def test_cleanup_attempts_all_resources_and_preserves_original_errors(state, keyboard, caplog):
    first = OSError("robot close failed")
    second = RuntimeError("camera close failed")
    robot = SimpleNamespace(close=Mock(side_effect=first))
    sensors = SimpleNamespace(shutdown=Mock(side_effect=second))

    assert close_runtime(state.motion, robot, keyboard=keyboard, sensors=sensors) == [
        ("robot_close", first), ("sensor_shutdown", second),
    ]
    assert state.motion.stop_signal.is_set()
    assert not keyboard.active and not keyboard.listener.is_alive()
    sensors.shutdown.assert_called_once_with(state.motion)
    assert not caplog.records


@pytest.fixture
def teleop(state, monkeypatch):
    from dexmani_real.teleop import audio

    monkeypatch.setattr(audio, "_find_player", lambda: None)
    feedback = audio.AudioFeedback()
    feedback.play = Mock(wraps=feedback.play)
    feedback.close = Mock(wraps=feedback.close)
    return TeleopLoop(
        state, RealConfig(), Mock(), control_dt_ns=50_000_000, task_label="test",
        sensors=Mock(), controller=Mock(), recording_dir=None, max_duration_s=1,
        keyboard=Mock(bindings={}), audio=feedback,
    )


@pytest.fixture
def preparing_teleop(teleop, clock, monkeypatch):
    teleop.keyboard.poll.return_value = ([], False)
    teleop.episode_cancel_epoch = teleop.runtime_state.motion.cancel_epoch
    teleop.episode_vr_epoch = teleop.sensors.channels.vr_connection_epoch.value = 1
    teleop.robot.hand_feedback_pending = False

    def read_feedback():
        arm, hand = np.zeros(1, ARM_STATE_DTYPE), np.zeros(1, HAND_STATE_DTYPE)
        arm["timestamp_ns"] = hand["timestamp_ns"] = clock.now
        return RobotState(arm, hand)

    teleop.robot.read_state.side_effect = read_feedback
    teleop.robot.hand_config = teleop.runtime.hand
    teleop.sensors.channels.vr_ring.read.side_effect = lambda: ({"connection_epoch": 1, "recv_ts_ns": clock.now}, 1)
    monkeypatch.setattr(time, "sleep", Mock(side_effect=[None]))
    return teleop


@pytest.mark.parametrize("offset_ns", [-1, 0, 1])
def test_teleop_start_observation_deadline(preparing_teleop, clock, offset_ns, monkeypatch):
    loop = preparing_teleop
    deadline = clock.now + int(INITIAL_STATE_TIMEOUT_S * 1e9)
    loop.robot.service_feedback.side_effect = lambda: setattr(clock, "now", deadline - 1)
    admit = loop.admit_observation

    def finish_validation(row):
        issues = admit(row)
        clock.now = deadline + offset_ns
        return issues

    monkeypatch.setattr(loop, "admit_observation", finish_validation)
    assert loop.wait_for_start_observation() is (offset_ns < 0)
    if offset_ns < 0:
        assert loop.pending_termination_reason is None
        assert not loop.runtime_state.motion.stop_signal.is_set()
    else:
        assert loop.termination_details[-1]["reason"] == "initial_observation_timeout"
        assert loop.runtime_state.motion.stop_signal.is_set()


def test_teleop_late_start_observation_blocks_admission(preparing_teleop, clock, monkeypatch):
    loop = preparing_teleop
    budget = int(INITIAL_STATE_TIMEOUT_S * 1e9)
    # 首次观测及时。伺服准备后的等待先遇到待刷新的手反馈，再在原截止取得有效观测。
    samples = iter([(clock.now, False), (clock.now + budget // 2, True), (clock.now + budget, False)])

    def service():
        clock.now, loop.robot.hand_feedback_pending = next(samples)

    loop.robot.service_feedback.side_effect = service
    motion = loop.runtime_state.motion
    loop.robot.prepare_streaming.side_effect = lambda *args, **kwargs: motion.stop_signal.clear()
    admit = Mock(wraps=loop.runtime_state.admit_control)
    monkeypatch.setattr(loop.runtime_state, "admit_control", admit)
    assert not loop.start_episode(motion.cancel_epoch)
    loop.robot.prepare_streaming.assert_called_once()
    admit.assert_not_called()
    assert motion.stop_signal.is_set()
    assert loop.termination_details[-1]["reason"] == "initial_observation_timeout"


@pytest.mark.parametrize("source", ["arm", "hand"])
def test_teleop_waits_for_joint_sample_after_writer(preparing_teleop, clock, source):
    loop = preparing_teleop
    writer_finished_ns = clock.now
    before, after = loop.robot.read_state(), loop.robot.read_state()
    getattr(before, source)["timestamp_ns"] = writer_finished_ns - 1
    loop.robot.read_state = Mock(side_effect=[before, after])

    assert loop.wait_for_start_observation(after_ns=writer_finished_ns)
    assert loop.robot.read_state.call_count == 2


@pytest.mark.parametrize("condition, reason", [
    ("vr_generation", "initial_observation_unavailable: vr_waiting_for_current_connection"),
    ("hand_pending", "initial_joint_feedback_unavailable"),
    ("cancelled", "preparation_cancelled"),
])
def test_teleop_start_observation_failure_reason(preparing_teleop, clock, condition, reason):
    loop = preparing_teleop
    deadline = clock.now + int(INITIAL_STATE_TIMEOUT_S * 1e9)
    loop.robot.service_feedback.side_effect = lambda: setattr(clock, "now", deadline)
    if condition == "vr_generation":
        loop.episode_vr_epoch = loop.sensors.channels.vr_connection_epoch.value = 2
    elif condition == "hand_pending":
        loop.robot.hand_feedback_pending = True
    else:
        loop.runtime_state.motion.request_stop()
    assert not loop.wait_for_start_observation()
    assert loop.termination_details[-1]["reason"] == reason
    if condition == "cancelled":
        loop.robot.service_feedback.assert_not_called()


@pytest.fixture
def policy_session(state, keyboard, tmp_path, monkeypatch):
    import dexmani_real.deployment.session as module

    runtime = RealConfig(execution=ExecutionConfig(control_dt_s=.05, action_steps=1))
    monkeypatch.setattr(module, "SessionState", lambda: state)
    session = PolicySession(runtime, "unused", output_root=tmp_path)
    session.output_dir = tmp_path
    session.prepare_resources = Mock()
    session.start_devices = Mock()
    session.info = SimpleNamespace(n_obs_steps=1, future_steps=4)
    session.observations = SimpleNamespace(needs=ObservationNeeds())
    session.action_mapper = None
    session.effective_parameters = session.actual_processing = {}
    session.robot = Mock(feedback_next_ns=0)
    session.sensors = Mock()
    session.keyboard.listener = keyboard.listener
    session.keyboard.active = True
    session.keyboard.stop = Mock(wraps=session.keyboard.stop)
    closed = Future()
    closed.set_result(None)
    session.model = SimpleNamespace(future=None, close=Mock(return_value=closed))
    session.poll_operator = Mock(return_value=state.motion.cancel_epoch)
    episode = Rollout(
        state, session.runtime, session.info, episode_cancel_epoch=state.motion.cancel_epoch,
        robot=session.robot, sensors=session.sensors,
        observations=session.observations, action_mapper=None,
        model=session.model, max_duration_s=None, index=1, output_dir=tmp_path,
        record_raw=True, effective_parameters={},
    )

    def prepare(poll_operator):
        episode.scheduler.started_ns = time.monotonic_ns()
        episode.result.started_utc = "2026-01-01T00:00:00+00:00"

    episode.prepare = Mock(side_effect=prepare)
    factory = Mock(return_value=episode)
    monkeypatch.setattr(module, "Rollout", factory)
    monkeypatch.setattr(module, "configure_logging", lambda: None)
    return session, episode, factory


def recording_completion(*, failure=None, timed_out=False):
    return RecordingCompletion(
        save=True, reason="operator", error=failure, timed_out=timed_out,
        raw={
            "status": "failed" if failure is not None else "published",
            "path": "episode_001" if failure is None else None,
            "staging_path": ".tmp_episode_001" if failure is not None else None,
            "row_count": 1,
            "recording_truncated_reason": None,
            "error": str(failure) if failure is not None else None,
            "xhand_crc_counts": {},
            "submission_failure_path": None,
            "submission_persistence_error": None,
        },
    )


def test_finished_thread_still_needs_final_recording_publication(state):
    recording = TrialRecording(state)
    recorder = SimpleNamespace(
        # 模拟 finish 返回 None 后线程恰好退出；文件还未发布。
        writer_pending=False,
        finish=Mock(side_effect=[None, recording_completion()]),
    )
    recording.recorder = recorder

    assert not recording.finish("operator", wait=False)
    assert recording.recorder is recorder
    assert recording.finish("operator", wait=False)
    assert recording.recorder is None
    assert recorder.finish.call_count == 2


@pytest.mark.parametrize("pending", [False, True])
def test_failed_recording_releases_only_exited_writer(policy_session, pending):
    _, episode, _ = policy_session
    failure = OSError("write failed")
    completion = recording_completion(failure=failure, timed_out=pending)
    recorder = SimpleNamespace(
        writer_pending=pending, finish=Mock(return_value=completion),
        result=Mock(return_value={"status": "pending"}),
    )
    episode.recording.recorder = recorder

    with pytest.raises(OSError) as caught:
        episode.recording.finish("operator")

    assert caught.value is failure
    assert episode.recording.recorder is (recorder if pending else None)
    assert episode.snapshot_result().raw == completion.raw
    recorder.result.assert_not_called()


@pytest.mark.parametrize("stage,failure", [
    ("control", OSError("write failed")),
    ("finalize", OSError("close failed")),
    ("quit", FileExistsError("publish failed")),
    ("control", KeyboardInterrupt("interrupted")),
])
def test_policy_recording_failure_exits_session_and_saves_result(policy_session, stage, failure):
    session, episode, factory = policy_session
    completion = recording_completion(failure=failure)
    episode.recording.recorder = SimpleNamespace(
        writer_pending=False, finish=Mock(return_value=completion),
    )

    def step():
        if stage == "control":
            raise failure
        episode.stop("operator", run_end_reason=RunEndReason.OPERATOR)
        if stage == "quit":
            session.runtime_state.motion.request_quit()

    episode.step = Mock(side_effect=step)
    assert session.run() == 1

    factory.assert_called_once()
    session.robot.stop.assert_called_once()
    session.robot.close.assert_called_once()
    session.keyboard.stop.assert_called_once()
    session.sensors.shutdown.assert_called_once()
    session.model.close.assert_called_once()
    assert session.runtime_state.motion.stop_signal.is_set()
    assert session.runtime_state.motion.estop_request == isinstance(failure, KeyboardInterrupt)
    assert episode.recording.recorder is None
    saved = json.loads((session.output_dir / "session_result.json").read_text())
    assert saved["termination_reason"] == ("estop" if isinstance(failure, KeyboardInterrupt) else "failed")
    [result] = saved["episodes"]
    assert result["termination_reason"] == "failed" and result["raw"] == completion.raw
    assert result["errors"][0]["exception_type"] == type(failure).__name__


def test_policy_recording_wait_interrupt_preserves_finished_trial(policy_session):
    session, episode, _ = policy_session
    session.episode = episode
    session.episodes.append(episode.result)
    episode.result.termination_reason = "operator"

    def finish(*, on_interrupt, **kwargs):
        on_interrupt(KeyboardInterrupt())
        assert session.runtime_state.motion.estop_request
        return recording_completion()

    episode.recording.recorder = SimpleNamespace(writer_pending=False, finish=finish)

    assert session.close() == 1

    saved = json.loads((session.output_dir / "session_result.json").read_text())
    assert saved["termination_reason"] == "estop"
    assert saved["errors"][0]["stage"] == "recording_wait"
    [result] = saved["episodes"]
    assert result["termination_reason"] == "operator" and result["raw"]["status"] == "published"


def test_policy_model_close_failure_preserves_finished_trial(policy_session):
    session, episode, _ = policy_session
    session.episode = episode
    session.episodes.append(episode.result)
    episode.result.termination_reason = "operator"
    completion = recording_completion()
    episode.recording.recorder = SimpleNamespace(writer_pending=False, finish=Mock(return_value=completion))
    close = Future()
    close.set_exception(RuntimeError("model close failed"))
    session.model.close.return_value = close

    assert session.close() == 1

    saved = json.loads((session.output_dir / "session_result.json").read_text())
    assert saved["termination_reason"] == "failed"
    assert saved["errors"][0]["stage"] == "model_close"
    [result] = saved["episodes"]
    assert result["termination_reason"] == "operator" and result["raw"] == completion.raw


@pytest.mark.parametrize("pending", [False, True])
def test_shutdown_reports_all_timed_out_background_tasks(policy_session, monkeypatch, pending):
    import dexmani_real.deployment.session as module

    session, episode, _ = policy_session
    session.episode = episode
    session.episodes.append(episode.result)
    episode.result.termination_reason = "operator"
    episode.scheduler.started_ns = 1
    episode.result.duration_s = 2
    completion = recording_completion(failure=OSError("recording failed"), timed_out=pending)
    recorder = SimpleNamespace(
        writer_pending=pending, finish=Mock(return_value=completion),
    )
    episode.recording.recorder = recorder
    session.model.close.return_value = Future()
    monkeypatch.setattr(module, "MODEL_SHUTDOWN_TIMEOUT_S", 0)

    message = "recording writer, policy model" if pending else "policy model"
    with pytest.raises(BackgroundShutdownTimeout, match=f"^still active: {message}$"):
        session.close()
    assert episode.recording.recorder is (recorder if pending else None)
    session.model.close.assert_called_once()
    assert episode.result.duration_s == 2
    assert episode.result.termination_reason == "failed"
    saved = json.loads((session.output_dir / "session_result.json").read_text())
    assert saved["termination_reason"] == "failed"
    assert saved["episodes"][0]["raw"] == completion.raw


@pytest.fixture
def run_vr_session(teleop, state, monkeypatch):
    import dexmani_real.teleop.run as module

    for name, value in {
        "SessionState": state, "SensorChannels": teleop.sensors.channels,
        "SensorWorkers": teleop.sensors, "Robot": teleop.robot,
        "AudioFeedback": teleop.audio, "TeleopLoop": teleop, "VRController": teleop.controller,
        "load_vr_transform": None, "initialize_teleop": None, "configure_logging": None,
    }.items():
        monkeypatch.setattr(module, name, Mock(return_value=value))

    def build_keyboard(*, motion, bindings):
        teleop.keyboard.motion = motion
        teleop.keyboard.bindings.update(bindings)
        return teleop.keyboard

    monkeypatch.setattr(module, "Keyboard", build_keyboard)
    monkeypatch.setattr(module, "ActionMapper", Mock())
    runtime = replace(teleop.runtime, hand=replace(teleop.runtime.hand, enabled=False))
    return lambda: module.run_teleop(runtime, record=False, episodes_dir="unused", max_duration_s=1)


@pytest.mark.parametrize("stage", ["control", "finalize"])
def test_teleop_recording_failure_exits_session_without_success_audio(teleop, state, monkeypatch, stage, run_vr_session):
    import dexmani_real.teleop.run as module

    failure = OSError("recording failed")
    teleop.recording.recorder = SimpleNamespace(
        writer_pending=False, finish=Mock(return_value=recording_completion(failure=failure)),
    )

    def start(epoch):
        teleop.episode_cancel_epoch = epoch
        return True

    def service(timeout):
        if stage == "control":
            raise failure
        teleop.request_episode_end("operator", run_end_reason=RunEndReason.OPERATOR)
        return False

    teleop.start_episode = Mock(side_effect=start)
    teleop.service_episode = Mock(side_effect=service)
    teleop.keyboard.accept_operation.return_value = state.motion.cancel_epoch
    teleop.keyboard.poll.return_value = (["b"], False)
    final_audio = Mock()
    monkeypatch.setattr(module, "play_wav", final_audio)

    assert run_vr_session() == 1

    teleop.start_episode.assert_called_once()
    teleop.robot.close.assert_called_once()
    teleop.keyboard.stop.assert_called_once()
    teleop.sensors.shutdown.assert_called_once()
    teleop.audio.close.assert_called_once()
    final_audio.assert_not_called()
    assert state.motion.stop_signal.is_set() and teleop.pending_termination_reason == "failed"
    assert teleop.recording.recorder is None
    assert [call.args[0] for call in teleop.audio.play.call_args_list] == ["emergency"]


@pytest.fixture
def make_recording(tmp_path, monkeypatch):
    from dexmani_real.data import recorder as module

    written = Event()
    writer = SimpleNamespace(frame_count=0, open=Mock(), finish=Mock(), close=Mock())

    def append_frame(*args):
        writer.frame_count += 1
        written.set()

    writer.append_frame = append_frame
    monkeypatch.setattr(module, "RawWriter", Mock(return_value=writer))
    hand = SimpleNamespace(crc_counts={}, tactile_reset_metadata={}, tactile_calibration_metadata={})
    camera = CameraSnapshot(None, CameraIntrinsics(8, 6, 5, 5, 4, 3, "none", (0,) * 5), .001, None)
    recorder = module.EpisodeRecorder(tmp_path / "raw", control_hz=20, hand=hand)

    def start():
        recorder.start(
            task_label="test", collection_source="policy_rollout", camera_snapshot=camera, effective_parameters={},
        )
        assert recorder.append(object()) is None
        assert written.wait(3)
        return recorder

    yield start
    if recorder.writer_pending:
        recorder.finish(save=False, reason="test cleanup")


@pytest.mark.parametrize("kind,failed_check,record_raw", [
    ("policy", "listener", True), ("policy", "device", True),
    ("teleop", "listener", True), ("teleop", "device", True),
    ("policy", "listener", False),
])
def test_discard_survives_failure_before_event_poll(
    kind, failed_check, record_raw, state, keyboard, teleop, run_vr_session, policy_session, make_recording,
):
    session, rollout, _ = policy_session
    recorder = make_recording() if record_raw else None

    def press_discard(keys, robot):
        keys.handle_key("d", True)
        assert state.motion.stop_signal.is_set()
        assert list(keys.events) == ["d"]
        if failed_check == "device":
            robot.check_health.side_effect = RobotError("device unavailable")
            robot.check_health()
        keys.listener.is_alive.return_value = False

    if kind == "policy":
        session.record_raw = rollout.record_raw = record_raw
        session.poll_operator = PolicySession.poll_operator.__get__(session)
        keys = session.keyboard

        def prepare(poll_operator):
            rollout.scheduler.started_ns = time.monotonic_ns()
            rollout.recording.recorder = recorder
            press_discard(keys, session.robot)

        rollout.prepare = prepare
        run_session = session.run
    else:
        keys = teleop.keyboard = keyboard
        keys.start = Mock()

        def start(epoch):
            assert state.begin_trial(epoch)
            teleop.episode_cancel_epoch = epoch
            teleop.recording.recorder = recorder
            press_discard(keys, teleop.robot)
            return True

        teleop.start_episode = start
        teleop.check_vr_connection = lambda: True
        run_session = run_vr_session

    keys.allow_start()
    keys.handle_key("b", True)
    assert run_session() == 1
    assert state.motion.estop_request == (failed_check == "listener")
    assert not keys.events
    if kind == "policy":
        saved = json.loads((session.output_dir / "session_result.json").read_text())
        [result] = saved["episodes"]
        assert result["discard_requested"] is True
        assert result["raw"] == (None if recorder is None else recorder.completion.raw)
    if recorder is not None:
        assert not recorder.completion.save
        assert recorder.completion.raw["status"] == "not_published"
        assert not recorder.writer_pending
        assert list(recorder.data_dir.iterdir()) == []


def test_sigint_during_deferred_error_reporting_preserves_cleanup(
    teleop, state, run_vr_session, make_recording, monkeypatch,
):
    from dexmani_real.teleop import run as module

    recorder = make_recording()

    def start(epoch):
        assert state.begin_trial(epoch)
        teleop.episode_cancel_epoch = epoch
        teleop.recording.recorder = recorder
        return True

    def quit_session(timeout):
        state.motion.request_quit()
        teleop.request_episode_end("operator quit", run_end_reason=RunEndReason.QUIT)
        return False

    teleop.start_episode = start
    teleop.service_episode = quit_session
    teleop.keyboard.accept_operation.return_value = state.motion.cancel_epoch
    teleop.keyboard.poll.return_value = (["b"], False)
    failure = OSError("device close failed")
    teleop.robot.close.side_effect = failure
    teleop.sensors.shutdown.side_effect = RuntimeError("sensor close failed")
    logger_log = module.logger.log
    interrupted = []

    def interrupt_error_log(level, message, *args, **kwargs):
        if message == "teleop %s failed" and args == ("robot_close",):
            assert kwargs["exc_info"][1] is failure
            assert recorder.completion.save and recorder.completion.reason == "quit" and not recorder.writer_pending
            teleop.keyboard.stop.assert_called_once()
            teleop.sensors.shutdown.assert_called_once()
            teleop.audio.close.assert_called_once()
            interrupted.append(True)
            signal.raise_signal(signal.SIGINT)
        return logger_log(level, message, *args, **kwargs)

    monkeypatch.setattr(module.logger, "log", interrupt_error_log)

    assert run_vr_session() == 1
    assert interrupted == [True]
    assert state.motion.estop_request and state.motion.stop_signal.is_set()
    assert recorder.completion.raw["status"] == "published"


def test_teleop_partial_submission_never_commits_ik_or_complete_raw(teleop, connected_robot, mailbox, sdk_hand):
    from dexmani_real.control.actions import ActionResult
    from dexmani_real.robot.xhand.driver import COMMUNICATION_CRC_ERROR_CODE

    robot = connected_robot
    teleop.robot = robot
    teleop.episode_cancel_epoch = robot.motion.cancel_epoch
    teleop.episode_vr_epoch = teleop.sensors.channels.vr_connection_epoch.value = 1
    teleop.last_command = teleop.hold_reason = teleop.target_deadline_ns = None
    teleop.recording.recorder = Mock(submission_failures=[])
    teleop.controller.compute_target.return_value = (
        ActionResult(robot.arm_lower, robot.hand_upper), robot.arm_lower, 0,
    )
    robot.hand = sdk_hand
    sdk_hand.control.send_command.return_value = SimpleNamespace(error_code=COMMUNICATION_CRC_ERROR_CODE)
    now = time.monotonic_ns()
    feedback = robot.read_state()
    row = SimpleNamespace(arm=feedback.arm, hand=feedback.hand, control_timestamp_ns=now,
                          vr={"connection_epoch": 1, "recv_ts_ns": now})
    teleop.execute_control_step(row)
    assert mailbox.take_goal() is not None
    assert mailbox.stop.is_set()
    assert teleop.termination_details[-1]["reason"] == "XHand command delivery unconfirmed after write CRC replies"
    teleop.controller.commit.assert_not_called()
    teleop.recording.recorder.append.assert_not_called()


@pytest.mark.parametrize("disk_failure", [False, True])
def test_teleop_submission_failure_record(teleop, episode_io, mailbox, monkeypatch, disk_failure):
    from pathlib import Path

    from dexmani_real.control.actions import ActionResult

    robot, row, recorder = episode_io("teleop")
    teleop.robot, teleop.recording.recorder = robot, recorder
    teleop.episode_cancel_epoch = robot.motion.cancel_epoch
    teleop.episode_vr_epoch = teleop.sensors.channels.vr_connection_epoch.value = 1
    teleop.last_command = teleop.hold_reason = teleop.target_deadline_ns = None
    teleop.controller.compute_target.return_value = (
        ActionResult(robot.arm_lower, robot.hand_upper), robot.arm_lower, 0,
    )
    # One good action is already part of this episode.
    teleop.execute_control_step(row)
    error = OSError("SDK connection lost")
    robot.hand.control.send_command.side_effect = error
    previous = teleop.last_command
    with pytest.raises(OSError) as caught:
        teleop.execute_control_step(row)
    assert caught.value is error
    assert teleop.last_command is previous
    assert teleop.controller.commit.call_count == 1
    if disk_failure:
        monkeypatch.setattr("dexmani_real.data.recorder.write_json", Mock(side_effect=PermissionError("read-only")))
    teleop.request_episode_end("episode_failed", run_end_reason=RunEndReason.FAILED)
    assert teleop.recording.finish(teleop.pending_termination_reason)
    raw = teleop.recording.completion.raw
    assert raw["status"] == "published" and raw["row_count"] == 1
    if disk_failure:
        assert raw["submission_persistence_error"]["message"] == "read-only"
        event, = raw["submission_failures"]
    else:
        data = json.loads(Path(raw["submission_failure_path"]).read_text())
        assert data["collection_source"] == "teleop"
        event, = data["events"]
    assert event["message"] == str(error) and event["exception_type"] == "OSError"
    assert event["attempt_sequence"] == 2
    assert event["hand_writes"] == [{"return_code": None, "reply_ns": None}]
    assert event["arm_status"] == "published_to_mailbox" and event["outcome"] == "submission_unknown"


def test_vr_wrist_mapping_to_mailbox_and_raw(teleop, episode_io, mailbox):
    from dexmani_real.control.actions import ActionMapper
    from dexmani_real.data.raw import RawReader
    from dexmani_real.runtime.teleop_timing import summarize_control
    from dexmani_real.teleop.vr import VRController

    robot, row, recorder = episode_io("teleop")
    cfg = teleop.runtime
    mapper = ActionMapper.for_mode("eef", arm=cfg.arm, hand=cfg.hand, motion=cfg.motion, environment=cfg.environment)
    retargeter = Mock()
    retargeter.retarget.side_effect = [(None, "landmarks rejected"), (cfg.hand.home_qpos_rad, None)]
    events = []

    def record(event, **fields):
        events.append({"event": event, **fields})

    teleop.controller = VRController(mapper, retargeter, cfg.teleop, np.eye(3), timing=Mock(add=record))
    teleop.robot, teleop.recording.recorder = robot, recorder
    teleop.episode_cancel_epoch = robot.motion.cancel_epoch
    teleop.episode_vr_epoch = teleop.sensors.channels.vr_connection_epoch.value = 1
    teleop.last_command = teleop.hold_reason = teleop.target_deadline_ns = None
    arm = row.arm.copy()
    arm["qpos"] = cfg.arm.home_qpos
    row = replace(row, arm=arm)
    teleop.controller.reset(row)
    row = replace(row, vr={**row.vr, "wrist_pos": np.array([0.005, 0., 0.])})
    teleop.execute_control_step(row)
    assert teleop.hold_reason == "landmarks rejected"
    assert mailbox.take_goal() is None
    robot.hand.control.send_command.assert_not_called()
    teleop.execute_control_step(row)
    assert teleop.hold_reason is None
    assert summarize_control(events)["hand_retarget"]["failed_samples"] == 1
    assert [event["event"] for event in events].count("ik") == 1
    goal = mailbox.take_goal()["q_goal"]
    assert np.any(goal != row.arm["qpos"][0])
    robot.hand.control.send_command.assert_called_once()
    sdk_target = [finger.position for finger in robot.hand.command.finger_command]
    assert teleop.recording.finish("operator")
    with RawReader(teleop.recording.completion.raw["path"]) as reader:
        assert reader.num_frames == 1
        np.testing.assert_array_equal(reader["arm_qpos"][0], row.arm["qpos"][0])
        np.testing.assert_array_equal(reader["action_arm_joint_target"][0], goal)
        np.testing.assert_array_equal(reader["action_hand_joint_target"][0], sdk_target)


@pytest.mark.parametrize("stage", ["hand_retarget", "ik"])
@pytest.mark.parametrize("diagnostic_error", [OSError, KeyboardInterrupt])
def test_vr_solver_error_survives_failed_timing(teleop, stage, diagnostic_error):
    from dexmani_real.geometry.pose import Pose
    from dexmani_real.teleop.vr import VRController

    primary = RuntimeError("solver failed")
    mapper = Mock()
    mapper.solver.workspace = np.array([[-1, 1]] * 3)
    mapper.solver.compute_eef_pose_base.return_value = Pose(np.zeros(3), np.array([1., 0., 0., 0.]))
    retargeter = Mock() if stage == "hand_retarget" else None
    if retargeter is not None:
        retargeter.retarget.side_effect = primary
    else:
        mapper.map_eef.side_effect = primary

    failures = []

    def record(event, **fields):
        if event == stage:
            failures.append(fields["rejection_reason"])
            raise diagnostic_error("trace interrupted")

    teleop.controller = VRController(mapper, retargeter, teleop.runtime.teleop, np.eye(3), timing=Mock(add=record))
    row = SimpleNamespace(
        arm={"qpos": [np.zeros(7)]}, hand={"qpos": [np.zeros(12)]},
        vr={"wrist_pos": np.zeros(3), "wrist_quat_wxyz": np.array([1., 0., 0., 0.]), "landmarks": np.zeros((21, 3))},
        control_timestamp_ns=1, observation_timestamp_ns=1,
    )
    teleop.target_deadline_ns = None
    recorder = teleop.recording.recorder = Mock()
    with pytest.raises(RuntimeError) as caught:
        teleop.execute_control_step(row)
    assert caught.value is primary
    assert failures == [str(primary)]
    assert teleop.runtime_state.motion.stop_signal.is_set()
    assert teleop.runtime_state.motion.estop_request == (diagnostic_error is KeyboardInterrupt)
    assert teleop.controller.ik_reference is None
    teleop.robot.send_action.assert_not_called()
    recorder.append.assert_not_called()


def test_policy_session_result_preserves_failure_without_raw(policy_session, connected_robot, sdk_hand, clock):
    session, rollout, _ = policy_session
    robot = rollout.robot = connected_robot
    rollout.record_raw = False
    robot.hand = sdk_hand
    sdk_hand.control.send_command.return_value = SimpleNamespace(error_code=12345, error_message="SDK error")
    with pytest.raises(RobotError) as failure:
        rollout._submit_action(RobotCommand(hand_qpos=robot.hand_upper), expires_ns=clock.now + 1000)
    session.episodes.append(rollout.result)
    session.save_results()
    episode, = json.loads((session.output_dir / "session_result.json").read_text())["episodes"]
    event, = episode["submission_failures"]
    assert episode["index"] == 1 and episode["raw"] is None
    assert event["arm_status"] == "not_requested" and event["outcome"] == "submission_unknown"
    assert event["hand_writes"] == [{"reply_ns": clock.now, "return_code": 12345}]
    assert event["message"] == str(failure.value)


def test_replay_timing_uses_only_the_rows_own_publication():
    from dexmani_real.runtime.teleop_timing import summarize_timing

    # 相邻控制行可以观察到相同的单调时刻，较早行的发布不能归给较晚的拒绝。
    samples = [
        {"event": "arm_publish", "timestamp_ns": 100},
        {"event": "replay_row", "raw_row": 0, "timestamp_ns": 90, "finished_ns": 100,
         "arm_published_ns": 100, "accepted": False},
        {"event": "replay_row", "raw_row": 1, "timestamp_ns": 100, "finished_ns": 110,
         "arm_published_ns": None, "accepted": False},
    ]
    empty = {"samples": [], "dropped": 0}
    trace = {"control": {"samples": samples, "dropped": 0}, "servo": empty, "feedback": empty,
             "metadata": {"mode": "replay", "servo_hz": 100, "feedback_max_age_s": .2}}
    rows = summarize_timing(trace)["replay"]["rows"]
    assert [row["arm_published_ns"] for row in rows] == [100, None]
    assert all(not row["accepted"] for row in rows)


def test_replay_endpoint_trace_interrupt_preserves_feedback_failure(connected_robot, keyboard, monkeypatch):
    from dexmani_real.replay import run
    from dexmani_real.replay.trajectory import Trajectory

    robot = connected_robot
    row = robot.read_state()
    trajectory = Trajectory(20, row.arm["qpos"], row.hand["qpos"], 0)
    failure = OSError("feedback lost during endpoint dwell")
    timing = Mock()

    def record(event, **fields):
        if event == "replay_endpoint":
            raise KeyboardInterrupt()

    timing.add.side_effect = record
    keyboard.start = Mock()
    robot.connect = Mock()
    def check_feedback():
        if robot.last_submission is not None:
            raise failure

    robot.service_feedback = check_feedback
    robot.hand.control = None
    monkeypatch.setattr(run, "Robot", Mock(return_value=robot))
    monkeypatch.setattr(run, "Keyboard", Mock(return_value=keyboard))
    monkeypatch.setattr(run, "MotionAuthority", lambda: robot.motion)
    monkeypatch.setattr(run, "load_trajectory", Mock(return_value=trajectory))
    monkeypatch.setattr(run, "TeleopTiming", Mock(return_value=timing))
    robot.hand.hold_feedback_max_age_s = robot.hand_config.feedback_max_age_s
    with pytest.raises(OSError) as caught:
        run.run_replay("unused", RealConfig(), timing_output="unused")
    assert caught.value is failure and robot.motion.estop_request
    assert robot.last_submission.outcome == "complete_submission"
    assert not robot.connected


def test_vr_rejected_target_reuses_only_unexpired_previous_command(teleop, connected_robot, mailbox, clock):
    from dexmani_real.control.actions import ActionResult

    robot = connected_robot
    teleop.sensors.channels.vr_ring.read.return_value = ({"connection_epoch": 1, "recv_ts_ns": clock.now}, 1)
    row = read_observation(teleop.sensors.channels, robot, needs=teleop.capture_needs)
    teleop.robot = robot
    teleop.episode_cancel_epoch = robot.motion.cancel_epoch
    teleop.episode_vr_epoch = teleop.sensors.channels.vr_connection_epoch.value = 1
    teleop.last_command = teleop.hold_reason = teleop.target_deadline_ns = None
    rejected = ActionResult(None, None, "final_eef_workspace")
    compute = teleop.controller.compute_target
    compute.return_value = rejected, robot.arm_lower, 0
    teleop.execute_control_step(row)
    assert mailbox.take_goal() is None
    teleop.controller.commit.assert_not_called()
    compute.return_value = ActionResult(robot.arm_lower, robot.hand_upper), robot.arm_lower, 0
    teleop.execute_control_step(row)
    previous = mailbox.take_goal()
    clock.now += 1
    row = replace(row, control_timestamp_ns=clock.now)
    compute.return_value = rejected, robot.arm_lower, 0
    teleop.execute_control_step(row)
    repeated = mailbox.take_goal()
    np.testing.assert_array_equal(repeated["q_goal"], previous["q_goal"])
    assert repeated["expires_ns"] == previous["expires_ns"]
    assert teleop.controller.commit.call_args.kwargs["eef_pose"] is None
    clock.now = int(previous["expires_ns"])
    # Even a fresh control tick cannot renew the rejected target.
    arm, hand = row.arm.copy(), row.hand.copy()
    arm["timestamp_ns"] = hand["timestamp_ns"] = clock.now
    row = replace(row, arm=arm, hand=hand, control_timestamp_ns=clock.now,
                  vr={**row.vr, "recv_ts_ns": clock.now})
    teleop.execute_control_step(row)
    assert mailbox.take_goal() is None
    assert teleop.termination_details[-1]["reason"] == "target_expired"


def test_camera_read_propagates_first_callback_failure():
    from dexmani_real.sensor.realsense import RealSenseCamera

    camera = RealSenseCamera(RealConfig().camera)
    first = OSError("camera disconnected")
    frame = Mock()
    frame.as_frameset.side_effect = [first, RuntimeError("invalid frameset")]
    camera.receive_frame(frame)
    camera.receive_frame(frame)
    with pytest.raises(OSError) as caught:
        camera.read(timeout_s=0)
    assert caught.value is first


def test_policy_constructor_failure_closes_discard_window(policy_session):
    session, _, factory = policy_session
    factory.side_effect = ValueError("invalid episode metadata")

    assert session.run() == 1
    session.runtime_state.request_discard()
    assert not session.runtime_state.freeze_trial()
    assert not session.episodes
    session.robot.prepare_streaming.assert_not_called()
    assert session.errors[0]["message"] == "invalid episode metadata"


def test_policy_stop_confirmation_failure_after_operator_end(policy_session):
    session, episode, factory = policy_session
    episode.step = lambda: episode.stop("operator input", run_end_reason=RunEndReason.OPERATOR)
    duration_at_stop = []

    def stop():
        duration_at_stop.append(episode.result.duration_s)
        raise RobotError("standstill unconfirmed")

    session.robot.stop.side_effect = stop
    assert session.run() == 1
    factory.assert_called_once()
    saved = json.loads((session.output_dir / "session_result.json").read_text())
    result, = saved["episodes"]
    assert saved["errors"] == [] and saved["termination_reason"] == "failed"
    assert result["termination_reason"] == "failed"
    assert result["termination_details"] == "operator input"
    assert duration_at_stop == [result["duration_s"]]
    assert result["errors"] == [{"stage": "stop", "exception_type": "RobotError", "message": "standstill unconfirmed"}]


def test_model_task_drains_before_idle_and_cannot_restore_old_episode(policy_session):
    session, episode, _ = policy_session
    state = session.runtime_state
    assert state.begin_trial(state.motion.cancel_epoch)
    session.episode = episode
    session.episodes.append(episode.result)
    episode.stop("operator input", run_end_reason=RunEndReason.OPERATOR)
    model = session.model
    model.future = Future()
    session.keyboard.allow_start()
    session.poll_operator = Mock(return_value=None)

    def poll_model():
        assert session.episode is episode
        assert session.handle_command_batch(["b"]) is None
        assert episode.recording.discard_requested is False
        state.request_discard()
        future = model.future
        model.future = None
        future.set_result(np.ones((2, 19)))
        return future

    model.poll = poll_model
    session.finish_episode()
    assert session.episode is None and model.future is None
    assert episode.scheduler.plan is None and episode.scheduler.query is None
    assert episode.result.raw is None and not episode.result.discard_requested


def test_policy_failed_recorder_start_finalizes_before_session_exits(policy_session, monkeypatch):
    session, episode, _ = policy_session
    episode.prepare = Rollout.prepare.__get__(episode)
    episode.start_observation = Mock(return_value=object())
    episode.policy_info.task_name = "test"
    session.model.warmed_up = True
    error = OSError("writer open failed")
    recorder = SimpleNamespace(
        start=Mock(side_effect=error), writer_pending=False,
        finish=Mock(return_value=recording_completion(failure=error)),
    )
    monkeypatch.setattr("dexmani_real.deployment.rollout.EpisodeRecorder", lambda *a, **kw: recorder)
    assert session.run() == 1
    session.robot.prepare_streaming.assert_not_called()
    recorder.finish.assert_called_once()
    assert episode.recording.recorder is None
    assert episode.result.started_utc is None and episode.result.termination_reason == "preparation_failed"
    assert episode.result.errors == [{"stage": "preparation", "exception_type": "OSError", "message": str(error)}]
    session.runtime_state.request_discard()
    assert not session.runtime_state.freeze_trial()


def test_policy_control_fault_survives_hoi_teardown_and_physical_stop_failure(policy_session):
    session, episode, _ = policy_session
    episode.observations.needs = ObservationNeeds(hoi=True)
    episode.step = Mock(side_effect=RobotError("device lost"))
    episode._request_hoi = Mock(side_effect=OSError("HOI channel unavailable"))
    session.robot.stop.side_effect = RobotError("stop unconfirmed")
    assert session.run() == 1
    saved = json.loads((session.output_dir / "session_result.json").read_text())
    result, = saved["episodes"]
    assert result["termination_reason"] == "failed"
    assert saved["errors"] == []
    assert [(e["stage"], e["message"]) for e in result["errors"]] == [
        ("control", "device lost"), ("episode_stop", "HOI channel unavailable"), ("stop", "stop unconfirmed"),
    ]
    session.model.close.assert_called_once()


def test_episode_limit_closes_devices_before_final_recording(policy_session):
    session, episode, factory = policy_session
    session.num_episodes = 1
    episode.step = lambda: episode.stop("time budget", run_end_reason=RunEndReason.DURATION_COMPLETE)

    def finish(**kwargs):
        session.robot.close.assert_called_once()
        session.keyboard.stop.assert_called_once()
        session.sensors.shutdown.assert_called_once()
        return recording_completion()

    episode.recording.recorder = SimpleNamespace(writer_pending=False, finish=finish)
    assert session.run() == 0
    factory.assert_called_once()
    result, = json.loads((session.output_dir / "session_result.json").read_text())["episodes"]
    assert result["termination_reason"] == "duration_complete" and result["raw"]["status"] == "published"


@pytest.mark.parametrize("app", ["teleop", "policy"])
def test_stop_failure_propagates_inside_callers_exception_handler(app, teleop, policy_session, state):
    _, episode, _ = policy_session
    failure = RobotError("physical stop failed")
    if app == "teleop":
        def prepare(epoch):
            teleop.episode_cancel_epoch = epoch
            return False

        teleop.start_episode = prepare
        teleop.robot.stop.side_effect = failure

        def run():
            teleop.run_episode(state.motion.cancel_epoch)
    else:
        episode.step = lambda: episode.stop("operator input", run_end_reason=RunEndReason.OPERATOR)
        episode.robot.stop.side_effect = failure

        def run():
            episode.run(poll_operator=lambda **kwargs: None)

    try:
        raise ValueError("already handled by caller")
    except ValueError:
        with pytest.raises(RobotError) as caught:
            run()
    assert caught.value is failure


def test_teleop_startup_failure_announces_emergency_before_loop_exists(teleop, run_vr_session, monkeypatch):
    from dexmani_real.teleop import run

    monkeypatch.setattr(run, "TeleopLoop", Mock(side_effect=RuntimeError("loop setup failed")))
    assert run_vr_session() == 1
    teleop.audio.play.assert_called_once_with("emergency")
    teleop.audio.close.assert_called_once()
    teleop.robot.close.assert_called_once()


@pytest.mark.parametrize("end", ["save", "discard", "health_failure", "stop_failure", "estop", "loop_error"])
def test_teleop_shutdown_audio_matches_session_outcome(
    teleop, state, run_vr_session, make_recording, monkeypatch, end,
):
    recorder = make_recording()
    exit_sound = Mock()
    monkeypatch.setattr("dexmani_real.teleop.run.play_wav", exit_sound)

    def start(epoch):
        assert state.begin_trial(epoch)
        teleop.episode_cancel_epoch = epoch
        teleop.recording.recorder = recorder
        return True

    def finish(timeout):
        if end == "estop":
            teleop.handle_operator_command("esc")
        else:
            if end == "discard":
                state.request_discard()
            teleop.handle_quit_key()
            teleop.handle_quit_key()
            teleop.handle_operator_command("q")
        if end == "health_failure":
            teleop.robot.check_health.side_effect = RuntimeError("final health failure")
        if end == "stop_failure":
            teleop.robot.stop.side_effect = RuntimeError("episode stop failed")
        if end == "loop_error":
            teleop.robot.check_health.side_effect = lambda: teleop.errors.append(("stop", RuntimeError("stop failed")))
        return False

    teleop.start_episode = start
    teleop.service_episode = finish
    teleop.keyboard.accept_operation.return_value = state.motion.cancel_epoch
    teleop.keyboard.poll.return_value = (["b"], False)
    failed = end not in {"save", "discard"}
    assert run_vr_session() == int(failed)
    events = [call.args[0] for call in teleop.audio.play.call_args_list]
    assert events == ([] if end == "estop" else ["quit"]) + (["emergency"] if failed else [end])
    assert exit_sound.call_count == int(not failed)
    assert recorder.completion.save == (end != "discard")
    assert recorder.completion.raw["status"] == ("not_published" if end == "discard" else "published")
    if end in {"save", "health_failure", "loop_error"}:
        assert recorder.completion.reason == "quit"
    assert not recorder.writer_pending
    for close in (teleop.robot.close, teleop.sensors.shutdown, teleop.keyboard.stop, teleop.audio.close):
        close.assert_called_once()
