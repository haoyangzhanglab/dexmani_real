from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock

import av
import h5py
import numpy as np
import pytest
import zarr

from dexmani_real.data import recorder
from dexmani_real.data.export import ExportConfig, export_zarr
from dexmani_real.data.raw import RawDataError
from dexmani_real.data.raw_reader import RawReader
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.robot.commands import CommandSubmission, HandWrite, RobotCommand
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.observation import Observation

STAMPS = (1_000_000_117, 1_050_000_616, 6_050_000_617, 6_100_000_819)


def record(root, stamps):
    """模拟每两行一个连续段，仅段首提交动作。"""
    device = Mock(crc_counts={}, tactile_reset_metadata={}, tactile_calibration_metadata={})
    episode = recorder.EpisodeRecorder(root, control_hz=20, hand=device)
    color = CameraIntrinsics(16, 16, 95, 95, 8, 8, "distortion.none", (0,) * 5)
    episode.start(task_label="test", collection_source="policy_rollout", episode_index=1,
                  camera_snapshot=CameraSnapshot("test", color, 0.001, np.eye(4)), effective_parameters={})
    try:
        for i, stamp in enumerate(stamps):
            arm, hand = np.zeros(1, ARM_STATE_DTYPE), np.zeros(1, HAND_STATE_DTYPE)
            arm["timestamp_ns"] = hand["timestamp_ns"] = stamp
            camera = {
                "timestamp_ns": stamp, "ring_sequence": i + 1,
                "rgb": np.full((16, 16, 3), 50 * i, np.uint8), "depth": np.full((16, 16), 500, np.uint16),
            }
            row = Observation(arm, hand, camera, None, None, stamp + 10, stamp)
            if i % 2:
                episode.append(row)
                continue
            episode.mark_gap()
            cmd = RobotCommand(arm["qpos"][0] + i, hand["qpos"][0] + i)
            receipt = CommandSubmission(stamp + 11, stamp + 100, cmd, stamp + 100, stage="complete",
                                        arm_published_ns=stamp + 12, hand_confirmed=True,
                                        hand_writes=[HandWrite(stamp + 13, 0)])
            episode.append(row, receipt)
    finally:
        result = episode.finish(save=True, reason="operator")
    return result


def test_rgb_round_trip_across_long_gap(tmp_path):
    result = record(tmp_path, STAMPS)
    assert result.error is None
    with RawReader(result.raw["path"]) as reader:
        timing = reader.read_timing(source_clocks=["camera_ns"])
        np.testing.assert_array_equal(timing["control_ns"], STAMPS)
        np.testing.assert_array_equal(reader.segment_starts, [0, 2])
        with av.open(str(reader.rgb_path)) as video:
            assert video.streams.video[0].time_base == Fraction(1, 1_000_000)
            assert [frame.pts for frame in video.decode(video=0)] == [0, 50_000, 5_050_001, 5_100_001]
        assert len(list(reader.iter_rgb_frames(timing))) == len(STAMPS)
        timing["control_ns"][2] += 1000
        with pytest.raises(RawDataError, match="RGB timestamp mismatch"):
            list(reader.iter_rgb_frames(timing))


def test_export_holds_only_within_segments(tmp_path):
    path = record(tmp_path, STAMPS).raw["path"]
    with RawReader(path) as reader:
        targets = reader.read_action_targets(reader.read_timing())
        assert np.isnan(targets[1::2]).all()
        np.testing.assert_array_equal(targets[::2, 0], [0, 2])
    output = tmp_path / "data.zarr"
    export_zarr(path, output, fields=("action", "joint_state", "rgb"), processing=ExportConfig())
    data = zarr.open_group(str(output), mode="r")
    np.testing.assert_array_equal(data["meta/episode_ends"][:], [2, 4])
    np.testing.assert_array_equal(data["data/joint_state"][:], 0)
    np.testing.assert_array_equal(data["data/action"][:], targets[[0, 0, 2, 2]])


@pytest.mark.parametrize("interval_ns", [1, 2_147_483_647_000])
def test_unrepresentable_rgb_interval_is_not_published(tmp_path, interval_ns):
    result = record(tmp_path, [1_000_000_000, 1_000_000_000 + interval_ns])
    assert isinstance(result.error, ValueError)
    assert result.raw["status"] == "failed"
    assert not (tmp_path / "episode_001").exists()


def test_rgb_clock_checked_only_when_decoding(tmp_path):
    result = record(tmp_path, [1_000_000_000])
    with RawReader(result.raw["path"]) as reader:
        with av.open(str(reader.rgb_path), "w") as video:
            stream = video.add_stream("libx264", rate=20)
            stream.width = stream.height = 16
            stream.time_base = Fraction(1, 90_000)
            frame = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), np.uint8), format="rgb24")
            video.mux(stream.encode(frame))
            video.mux(stream.encode())
        timing = reader.read_timing()
        np.testing.assert_array_equal(reader["depth"][0], 500)
        with pytest.raises(RawDataError, match="RGB time base"):
            list(reader.iter_rgb_frames(timing))


def test_empty_raw_rejected_at_open(tmp_path):
    path = record(tmp_path, [1_000_000_000]).raw["path"]
    with h5py.File(Path(path) / "data.h5", "r+") as data:
        data["timing/rows"].resize(0, axis=0)
    with pytest.raises(RawDataError, match="no rows"):
        RawReader(path)


@pytest.mark.parametrize("published", [False, True])
def test_interrupt_during_publish(tmp_path, monkeypatch, published):
    publish = recorder.publish

    def interrupt(src, dst):
        if published:
            publish(src, dst)
        else:
            dst.mkdir()  # 同名目录属于另一段。
        raise KeyboardInterrupt

    monkeypatch.setattr(recorder, "publish", interrupt)
    result = record(tmp_path, [1_000_000_000])
    assert isinstance(result.error, KeyboardInterrupt)
    assert result.raw["status"] == ("published" if published else "failed")
    assert result.raw["path"] == (str(tmp_path / "episode_001") if published else None)
    if published:
        assert result.raw["staging_path"] is None
        with RawReader(result.raw["path"]) as reader:
            assert reader.num_frames == 1
    else:
        assert (Path(result.raw["staging_path"]) / "data.h5").is_file()
        assert not (tmp_path / "episode_001" / "data.h5").exists()
