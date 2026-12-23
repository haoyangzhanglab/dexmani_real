import json
from threading import Event

import numpy as np
import pytest

from dexmani_real.configs.xhand import HandConfig
from dexmani_real.devices.authority import MotionAuthority
from dexmani_real.devices.commands import HandHold, HandWrite
from dexmani_real.devices.hand.process import XHandProcess
from dexmani_real.runtime.record import EpisodeRecorder
from dexmani_real.storage import episode_manager, schema
from dexmani_real.storage.episode_manager import submission_failure_path
from dexmani_real.storage.hdf5_reader import RawReader
from dexmani_real.storage.hdf5_writer import RawWriter


@pytest.fixture
def recorder(tmp_path):
    recording = EpisodeRecorder(tmp_path, control_hz=16)
    recording.start(
        streams={},
        task_label="test",
        collection_source="teleop",
        camera_snapshot=None,
        hand=None,
        effective_parameters={},
        episode_index=1,
    )
    tick = np.zeros((), schema.TICK_DTYPE)
    tick["control_ns"] = tick["cutoff_ns"] = 100
    recording.ticks.append(tick)
    recording.seal()
    try:
        yield recording
    finally:
        recording.finish(save=False, reason="failed")


def test_hand_recording_keeps_source_ticks_and_unknown_calibration(tmp_path):
    hand = XHandProcess(HandConfig(), motion=MotionAuthority(), strict_crc=True)
    recording = EpisodeRecorder(tmp_path, control_hz=16)
    try:
        hand.tactile_metadata["tactile_calibration"] = {"calibrated": False, "bias_applied": None}
        hand.io.warnings.write(timestamp_ns=5)
        recording.start(
            streams={"hand": hand.io.feedback},
            task_label="test",
            collection_source="teleop",
            camera_snapshot=None,
            hand=hand,
            effective_parameters={},
        )
        assert hand.on_hold is not None
        hand.on_hold(HandHold(7, 9))
        tick = np.zeros((), dtype=schema.TICK_DTYPE)
        tick["control_ns"] = tick["cutoff_ns"] = 10
        recording.ticks.append(tick)
        hand.io.warnings.write(timestamp_ns=11)
        hold = HandHold(12, 20)
        hand.on_hold(hold)
        hold.hand_writes.append(HandWrite(started_ns=13, reply_ns=14, return_code=0))
        hold.hand_confirmed_ns = 15
        recording.seal()
        assert hand.on_hold is None
        result = recording.finish(save=True, reason="operator")
        assert result is not None and not result.errors
        with RawReader(tmp_path / result.raw["path"]) as raw:
            assert raw.hand_enabled
            assert raw.read_tactile_calibration() == {"calibrated": False, "bias_applied": None}
            assert raw.events.tolist() == [(11, 0, b"overcurrent")]
            assert raw.commands["tick"].tolist() == [-1, 0]
            assert raw.commands["kind"].tolist() == [b"hand_hold", b"hand_hold"]
            assert raw.commands["sdk_reply_ns"][1, 0] == 14
            assert raw.commands["hand_confirmed_ns"][1] == 15
    finally:
        recording.finish(save=False, reason="failed")
        hand.disconnect()


def test_resume_after_interrupted_wait(recorder, monkeypatch):
    release = Event()
    close = RawWriter.close

    def wait_for_release(writer):
        release.wait(5)
        close(writer)

    monkeypatch.setattr(RawWriter, "close", wait_for_release)
    try:
        assert recorder.finish(save=True, reason="operator", service=lambda: False) is None
    finally:
        release.set()
    result = recorder.finish(save=False, reason="failed", error_stages=["stop"])
    assert not result.errors
    assert result.raw["status"] == "published"
    with RawReader(recorder.data_dir / result.raw["path"]) as raw:
        assert raw.termination_reason == "operator"
        assert raw.source_metadata()["final_termination_reason"] == "failed"
    assert recorder.finish(save=False, reason="quit") is result


def test_discard_preserves_failure_report(recorder):
    failure = [{"tick": 0}]
    path = submission_failure_path(recorder.files.destination)
    result = recorder.finish(save=False, reason="failed", submission_failures=failure)
    assert result.raw["status"] == "not_published"
    assert result.raw["submission_failure_path"] == str(path)
    assert json.loads(path.read_text()) == {"collection_source": "teleop", "events": failure}
    assert list(recorder.data_dir.iterdir()) == [path]


def test_discard_report_conflict(recorder):
    path = submission_failure_path(recorder.files.destination)
    path.write_text("occupied")
    result = recorder.finish(save=False, reason="failed", submission_failures=[{"tick": 0}])
    assert result.raw["status"] == "failed"
    assert [stage for stage, _ in result.errors] == ["submission_failure_write"]
    assert path.read_text() == "occupied"
    assert list(recorder.data_dir.iterdir()) == [path]


def test_interrupted_after_publish(recorder, monkeypatch):
    publish = episode_manager.publish

    def interrupted(source, destination):
        publish(source, destination)
        raise KeyboardInterrupt

    monkeypatch.setattr(episode_manager, "publish", interrupted)
    result = recorder.finish(save=True, reason="operator")
    assert [stage for stage, _ in result.errors] == ["recording_disposition"]
    assert result.raw["status"] == "published"
    assert (recorder.data_dir / result.raw["path"] / "episode.json").is_file()
