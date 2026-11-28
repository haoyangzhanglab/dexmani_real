"""用真实 writer 线程和可控 I/O 验证发布、失败传播与收尾。"""

import json
import signal
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from av.error import InvalidDataError

from dexmani_real.data import recorder as module
from dexmani_real.data.raw import RawReader
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.observation import Observation

CAMERA = CameraSnapshot("test-camera", CameraIntrinsics(8, 6, 5, 5, 4, 3, "none", (0,) * 5), .00025, None)


def start_recording(recorder, **effective_parameters):
    recorder.start(
        task_label="test", collection_source="policy_rollout",
        camera_snapshot=CAMERA, effective_parameters=effective_parameters,
    )


@pytest.fixture
def recording(tmp_path, monkeypatch):
    writer = SimpleNamespace(
        frame_count=0, open=Mock(), append_frame=Mock(), finish=Mock(), close=Mock(),
    )

    def append(*args):
        writer.frame_count += 1

    writer.append_frame.side_effect = append
    monkeypatch.setattr(module, "RawWriter", lambda *args, **kwargs: writer)
    counts = {"read": 2, "write": 3}
    hand = SimpleNamespace(crc_counts=counts, tactile_reset_metadata={}, tactile_calibration_metadata={})
    recorder = module.EpisodeRecorder(tmp_path, control_hz=10, hand=hand)
    yield recorder, writer, counts
    recorder.finish(save=False, reason="test_cleanup", wait=False)
    if recorder.thread is not None:
        recorder.thread.join(timeout=3)
        assert not recorder.writer_pending


def test_published_raw_preserves_camera_tactile_parameters_and_crc(tmp_path):
    counts = {"read_errors": 2, "unconfirmed_writes": 3}
    hand = SimpleNamespace(
        crc_counts=counts, tactile_reset_metadata={"confirmed": True}, tactile_calibration_metadata={"bias_applied": True},
    )
    recorder = module.EpisodeRecorder(tmp_path, control_hz=10, hand=hand)
    depth = np.full((6, 8), 1000, dtype=np.uint16)
    arm_state = np.zeros(1, dtype=ARM_STATE_DTYPE)
    hand_state = np.zeros(1, dtype=HAND_STATE_DTYPE)
    arm_state["timestamp_ns"] = 1
    for field in ("timestamp_ns", "tactile_aggregate_timestamp_ns", "tactile_dense_timestamp_ns"):
        hand_state[field] = 1
    row = Observation(
        arm=arm_state, hand=hand_state,
        camera={"rgb": np.zeros((6, 8, 3), dtype=np.uint8), "depth": depth, "ring_sequence": 1, "timestamp_ns": 1},
        vr=None, point_cloud=None, control_timestamp_ns=1, observation_timestamp_ns=2,
    )
    counts["read_errors"] += 5
    start_recording(recorder, seed=42)
    try:
        assert recorder.append(row) is None
        counts["read_errors"] += 2
    finally:
        completion = recorder.finish(save=True, reason="operator")
    assert completion.error is None
    with RawReader(completion.raw["path"]) as reader:
        assert reader.read_camera() == CAMERA
        np.testing.assert_array_equal(reader["depth"][0], depth)
        assert reader.num_frames == 1 and np.isnan(reader["action_arm_joint_target"][0]).all()
        assert reader.meta["task_label"] == "test" and reader.meta["collection_source"] == "policy_rollout"
        assert json.loads(reader.meta["effective_parameters"]) == {
            "seed": 42, "tactile_reset": {"confirmed": True}, "tactile_calibration": {"bias_applied": True},
        }
        expected_crc = {"read_errors": 2, "unconfirmed_writes": 0}
        assert json.loads(reader.meta["xhand_crc_counts_json"]) == completion.raw["xhand_crc_counts"] == expected_crc


def test_metadata_failure_is_reported_before_staging(recording):
    recorder, writer, _ = recording
    with pytest.raises(ValueError) as error:
        start_recording(recorder, invalid=float("nan"))
    completion = recorder.finish(save=True, reason="failed")
    assert completion.error is error.value and completion.raw["status"] == "failed"
    assert completion.raw["staging_path"] is None
    writer.open.assert_not_called()


@pytest.mark.parametrize("stage,failure", [
    ("open", PermissionError("cannot create data.h5")),
    ("append_frame", InvalidDataError(1, "encode failed")),
    ("finish", OSError("disk full")),
    ("close", RuntimeError("writer close failed")),
    ("publish", FileExistsError("destination already exists")),
])
def test_recording_failure_preserves_original_exception_and_staging(recording, monkeypatch, stage, failure):
    recorder, writer, _ = recording
    if stage == "publish":
        monkeypatch.setattr(module, "publish", Mock(side_effect=failure))
    else:
        getattr(writer, stage).side_effect = failure

    if stage == "open":
        with pytest.raises(type(failure)) as caught:
            start_recording(recorder)
        assert caught.value is failure
    else:
        start_recording(recorder)
        recorder.append(object())
    completion = recorder.finish(save=True, reason="operator")

    assert completion.error is recorder.error is failure
    assert not recorder.writer_pending
    writer.close.assert_called_once()
    raw = completion.raw
    assert raw["status"] == "failed" and raw["error"] == str(failure)
    assert raw["path"] is None and raw["staging_path"] == str(recorder.staging_path)
    assert recorder.staging_path.is_dir()
    # 再次收尾只能继续报告原始失败，不能重试发布或删除失败数据。
    assert recorder.finish(save=False, reason="quit") is completion
    assert recorder.staging_path.is_dir()


def test_writer_cleanup_error_does_not_replace_first_failure(recording):
    recorder, writer, _ = recording
    first = OSError("write failed")
    writer.append_frame.side_effect = first
    close_failure = ValueError("close also failed")
    writer.close.side_effect = close_failure
    start_recording(recorder)
    recorder.append(object())

    completion = recorder.finish(save=True, reason="operator")
    assert completion.error is first
    assert completion.secondary_errors == (("writer_close", close_failure),)


def test_pending_writer_keeps_first_disposition_and_publishes_only_after_close(recording):
    recorder, writer, counts = recording
    closing, release = Event(), Event()

    def close():
        closing.set()
        assert release.wait(3)

    writer.close.side_effect = close
    try:
        start_recording(recorder)
        recorder.append(object())
        counts["read"] += 1
        assert recorder.finish(save=True, reason="operator", wait=False) is None
        assert closing.wait(3)
        assert recorder.result()["status"] == "pending"
        assert recorder.staging_path.is_dir() and recorder.result()["path"] is None
        assert recorder.finish(save=False, reason="quit", wait=False) is None
    finally:
        release.set()

    recorder.thread.join(timeout=3)
    assert not recorder.writer_pending and recorder.result()["status"] == "pending"
    completion = recorder.finish(save=False, reason="quit")
    assert completion.save and completion.reason == "operator"
    assert not recorder.writer_pending and completion.raw is recorder.result()
    assert completion.raw["status"] == "published"
    assert completion.raw["xhand_crc_counts"] == {"read": 1, "write": 0}
    assert Path(completion.raw["path"]).is_dir() and recorder.staging_path is None


def test_timeout_remains_failure_after_writer_eventually_exits(recording, monkeypatch):
    recorder, writer, _ = recording
    entered, release = Event(), Event()

    def append(*args):
        entered.set()
        assert release.wait(3)
        writer.frame_count += 1

    writer.append_frame.side_effect = append
    writer.close.side_effect = OSError("late close failure")
    monkeypatch.setattr(module, "RECORDER_STOP_TIMEOUT_S", 0)
    try:
        start_recording(recorder)
        recorder.append(object())
        assert entered.wait(3)
        recorder.append(object())
        completion = recorder.finish(save=True, reason="operator")
        assert recorder.writer_pending and completion.timed_out
        assert isinstance(completion.error, TimeoutError)
        assert completion.raw["status"] == "failed" and completion.raw["row_count"] == 0
    finally:
        release.set()
    recorder.thread.join(timeout=3)

    assert writer.frame_count == 2
    assert recorder.finish(save=True, reason="quit") is completion
    assert recorder.staging_path.is_dir() and recorder.result()["path"] is None


def test_write_failure_stays_primary_when_close_times_out(recording, monkeypatch):
    recorder, writer, _ = recording
    closing, release = Event(), Event()
    first = OSError("disk full")
    writer.append_frame.side_effect = first

    def close():
        closing.set()
        assert release.wait(3)

    writer.close.side_effect = close
    monkeypatch.setattr(module, "RECORDER_STOP_TIMEOUT_S", 0)
    try:
        start_recording(recorder)
        recorder.append(object())
        assert closing.wait(3)
        completion = recorder.finish(save=True, reason="failed")
        assert completion.timed_out and completion.error is first
        assert completion.raw["status"] == "failed" and completion.raw["error"] == str(first)
        [(stage, error)] = completion.secondary_errors
        assert stage == "recording_stop_wait" and isinstance(error, TimeoutError)
    finally:
        release.set()


def test_open_error_survives_start_wait_timeout(recording, monkeypatch):
    recorder, writer, _ = recording
    first = OSError("cannot open recording")
    writer.open.side_effect = first
    wait = recorder.ready.wait

    def wait_at_deadline(timeout):
        assert wait(3)
        # 模拟就绪信号与超时竞争，超时返回前 writer 已登记首错。
        return False

    monkeypatch.setattr(recorder.ready, "wait", wait_at_deadline)
    with pytest.raises(OSError) as caught:
        start_recording(recorder)
    assert caught.value is first
    completion = recorder.finish(save=True, reason="failed")
    assert completion.error is first
    assert isinstance(completion.secondary_errors[0][1], TimeoutError)


@pytest.mark.parametrize("started", [False, True])
def test_thread_start_failure_keeps_handle_only_if_start_was_interrupted(recording, monkeypatch, started):
    recorder, writer, _ = recording
    start = module.threading.Thread.start
    failure = KeyboardInterrupt() if started else RuntimeError("cannot start writer thread")

    def fail_start(thread):
        if started:
            start(thread)
        raise failure

    monkeypatch.setattr(module.threading.Thread, "start", fail_start)
    with pytest.raises(type(failure)) as caught:
        start_recording(recorder)
    assert caught.value is failure and recorder.writer_pending == started

    completion = recorder.finish(save=False, reason="failed")
    assert completion.error is failure and not completion.timed_out
    assert writer.close.call_count == int(started)


def test_interrupt_during_wait_does_not_change_disposition_or_drop_frames(recording, monkeypatch):
    recorder, writer, _ = recording
    entered, release = Event(), Event()

    def append(*args):
        entered.set()
        assert release.wait(3)
        writer.frame_count += 1

    writer.append_frame.side_effect = append
    wait = recorder._writer_done.wait
    interrupts = []

    def interrupt_wait(duration):
        if not interrupts:
            signal.raise_signal(signal.SIGINT)
        return wait(duration)

    def interrupted(error):
        interrupts.append(error)
        release.set()

    monkeypatch.setattr(recorder._writer_done, "wait", interrupt_wait)
    try:
        start_recording(recorder)
        recorder.append(object())
        assert entered.wait(3)
        recorder.append(object())
        assert recorder.finish(save=True, reason="operator", wait=False) is None
        request = recorder.finish_request
        completion = recorder.finish(save=False, reason="quit", on_interrupt=interrupted)
    finally:
        release.set()

    assert len(interrupts) == 1 and isinstance(interrupts[0], KeyboardInterrupt)
    assert recorder.finish_request is request and completion.save and completion.reason == "operator"
    assert completion.raw["status"] == "published" and completion.raw["row_count"] == 2
    assert completion.error is None


@pytest.mark.parametrize("save,rows,issue", [
    (True, 2, None), (False, 2, None), (True, 0, None), (True, 2, "camera_stale"),
])
def test_save_discard_empty_and_truncated_recording(recording, save, rows, issue):
    recorder, _, _ = recording
    start_recording(recorder)
    for _ in range(rows):
        recorder.append(object())
    if issue:
        assert recorder.append(object(), quality_issue=issue) == issue
    recorder.finish(save=save, reason="operator")

    raw = recorder.result()
    assert raw["status"] == ("published" if save and rows else "not_published")
    assert raw["error"] is None and raw["recording_truncated_reason"] == issue
    assert raw["staging_path"] is None
    if save:
        assert raw["row_count"] == rows


def test_full_queue_saves_accepted_rows_as_truncated(recording):
    recorder, writer, _ = recording
    entered, release = Event(), Event()

    def append(*args):
        entered.set()
        assert release.wait(3)
        writer.frame_count += 1

    writer.append_frame.side_effect = append
    try:
        start_recording(recorder)
        recorder.append(object())
        assert entered.wait(3)
        for _ in range(recorder.queue.maxsize):
            assert recorder.append(object()) is None
        assert recorder.append(object()) == "recording_queue_full"
    finally:
        release.set()
    recorder.finish(save=True, reason="cancelled")

    raw = recorder.result()
    assert raw["status"] == "published" and raw["error"] is None
    assert raw["row_count"] == 1 + recorder.queue.maxsize
    assert raw["recording_truncated_reason"] == "recording_queue_full"


@pytest.mark.parametrize("disposition", ["discard", "writer_failed", "publish_failed", "timeout"])
def test_sidecar_survives_raw_disposition_once(recording, monkeypatch, disposition):
    recorder, writer, _ = recording
    event = {"attempt_sequence": 1, "outcome": "partial_submission"}
    write_json = Mock(wraps=module.write_json)
    monkeypatch.setattr(module, "write_json", write_json)
    if disposition == "publish_failed":
        monkeypatch.setattr(module, "publish", Mock(side_effect=OSError("publication failed")))
    if disposition == "writer_failed":
        writer.finish.side_effect = OSError("flush failed")
    release = Event()
    if disposition == "timeout":
        writer.close.side_effect = lambda: release.wait(3)
        monkeypatch.setattr(module, "RECORDER_STOP_TIMEOUT_S", 0)
    try:
        start_recording(recorder)
        recorder.append(object())
        recorder.submission_failures.append(event)
        result = recorder.finish(save=disposition != "discard", reason="failed")
        assert recorder.finish(save=True, reason="again") is result
        assert result.timed_out == (disposition == "timeout")
        assert result.raw["status"] == ("not_published" if disposition == "discard" else "failed")
        path = Path(result.raw["submission_failure_path"])
        assert json.loads(path.read_text())["events"] == [event]
        write_json.assert_called_once()
        if disposition == "discard":
            # The deleted episode still owns its sidecar name.
            name = path.name.split(".")[0].removeprefix("episode_")
            monkeypatch.setattr(module.time, "strftime", lambda fmt: name)
            other = module.EpisodeRecorder(recorder.data_dir, control_hz=10, hand=recorder.hand)
            try:
                start_recording(other)
                assert other.staging_path.name == f".tmp_episode_{name}_1"
            finally:
                other.finish(save=False, reason="discard")
    finally:
        release.set()


@pytest.mark.parametrize("reason", ["", "recording_incomplete"])
def test_recorder_cannot_publish_reason_rejected_by_raw_reader(episode_io, reason):
    _, row, recorder = episode_io("policy_rollout")
    recorder.append(row)
    completion = recorder.finish(save=True, reason=reason)
    assert completion.raw["status"] == "failed" and completion.raw["path"] is None
    assert "invalid termination_reason" in str(completion.error)
    assert recorder.staging_path.is_dir()
