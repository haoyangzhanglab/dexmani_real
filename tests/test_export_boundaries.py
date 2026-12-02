import errno
import io
import logging
from concurrent.futures import CancelledError
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
import zarr

from dexmani_real.config.perception import HOI_NUM_POINTS
from dexmani_real.config.xarm7 import ArmConfig
from dexmani_real.config.xhand import HandConfig
from dexmani_real.data import export
from dexmani_real.data.hoi import write_hoi
from dexmani_real.data.raw import (
    CAMERA_TIMING_FIELDS,
    RawReader,
    RawWriter,
    camera_metadata,
)
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.robot.commands import RobotCommand
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.observation import Observation
from scripts import export_zarr as cli

HOME = np.r_[ArmConfig().home_qpos, HandConfig().home_qpos_rad]
HDF5_SIGNATURE = bytes.fromhex("89 48 44 46 0D 0A 1A 0A")


def write_raw(path, values, starts):
    path.mkdir(parents=True)
    camera = CameraSnapshot("test", CameraIntrinsics(8, 8, 8, 8, 4, 4, "none", (0,) * 5), 0.001, np.eye(4))
    writer = RawWriter(path, control_hz=10)
    try:
        writer.open(dict(task_label="test", collection_source="policy_rollout", **camera_metadata(camera)))
        for i, value in enumerate(values):
            ns = (i + 1) * 100_000_000
            arm = np.zeros(1, dtype=ARM_STATE_DTYPE)
            hand = np.zeros(1, dtype=HAND_STATE_DTYPE)
            arm["timestamp_ns"] = hand["timestamp_ns"] = ns
            arm["qpos"], hand["qpos"] = HOME[:7], HOME[7:]
            for channel in ("aggregate", "dense"):
                hand[f"tactile_{channel}_timestamp_ns"] = ns
            row = Observation(
                arm, hand, {"timestamp_ns": ns, "ring_sequence": i + 1, "rgb": np.zeros((8, 8, 3), "u1"),
                            "depth": np.ones((8, 8), "u2")}, None, None, ns, control_timestamp_ns=ns,
            )
            writer.append_frame(row, RobotCommand(HOME[:7] + value, HOME[7:] + value), i in starts)
        writer.finish("operator", xhand_crc_counts={})
    finally:
        writer.close()


@pytest.fixture
def paths(tmp_path):
    source, target = tmp_path / "raw", tmp_path / "output.zarr"
    write_raw(source / "episode_a", [0.10, 0.11, 0.12], [0, 2])
    write_raw(source / "episode_c", [0.13, 0.14], [0])
    return source, target


def signature_only(source):
    episode = source / "episode_b"
    episode.mkdir(parents=True)
    (episode / "data.h5").write_bytes(HDF5_SIGNATURE)
    return episode


def run_export(paths, callback=None):
    return export.export_zarr(*paths, processing=export.ExportConfig(), fields=["action"], progress_callback=callback)


def check_published(paths, result):
    _, target = paths
    root = zarr.open_group(str(target), mode="r")
    expected = HOME + np.array([0.10, 0.11, 0.12, 0.13, 0.14])[:, None]
    np.testing.assert_array_equal(root["data/action"][:], expected.astype("f4"))
    np.testing.assert_array_equal(root["meta/episode_ends"][:], [2, 3, 5])
    assert root.attrs["source_episodes"] == ["episode_a", "episode_a", "episode_c"]
    assert root.attrs["source_row_ranges"] == [[0, 2], [2, 3], [0, 2]]
    assert result == {
        "path": str(target), "source_count": 2, "episode_count": 3, "total_frames": 5,
        "rejected_episodes": root.attrs["rejected_episodes"], "excluded_episodes": [],
    }
    assert not list(target.parent.glob(f".{target.name}.tmp-*"))


def check_unpublished(target):
    assert not target.exists()
    assert not list(target.parent.glob(f".{target.name}.tmp-*"))


@pytest.mark.parametrize("alternate_diagnostic", [False, True], ids=["installed_hdf5", "unknown_diagnostic"])
def test_export_skips_only_truncated_raw(paths, monkeypatch, alternate_diagnostic):
    episode = signature_only(paths[0])
    if alternate_diagnostic:
        open_hdf5 = h5py.File

        def open_file(path, mode):
            if path.parent == episode:
                raise OSError("unrecognized library diagnostic")
            return open_hdf5(path, mode)

        monkeypatch.setattr(h5py, "File", open_file)
    result = run_export(paths)
    check_published(paths, result)
    rejected, = result["rejected_episodes"]
    assert rejected["episode"] == "episode_b" and rejected["reason"]


def test_all_truncated(tmp_path):
    episode = signature_only(tmp_path)
    target = tmp_path / "output.zarr"
    with pytest.raises(ValueError, match="episode_b"):
        run_export((episode, target))
    check_unpublished(target)


def test_truncated_hoi_rejects_episode_only_when_requested(paths, tmp_path):
    source, _ = paths
    (source / "episode_a" / "hoi.h5").write_bytes(HDF5_SIGNATURE)
    template = {"object_names": ["cube"], "offsets": [0, HOI_NUM_POINTS],
                "points_local": np.zeros((HOI_NUM_POINTS, 3), dtype="f4")}
    with RawReader(source / "episode_c") as reader:
        frames = reader.num_frames
        poses = np.tile(np.eye(4), (frames, 1, 1, 1))
        poses[:, 0, 0, 3] = [0.2, 0.3]
        write_hoi(reader.path / "hoi.h5", template, poses, np.eye(4),
                  camera_timing=reader["timing/rows"].fields(CAMERA_TIMING_FIELDS)[:],
                  quality=[({},)] * frames, object_valid=np.ones((frames, 1), bool), tracking_config={})
    output = tmp_path / "objects.zarr"
    result = export.export_zarr(source, output, processing=export.ExportConfig(), fields=["object_pointcloud"])
    rejected, = result["rejected_episodes"]
    assert rejected["episode"] == "episode_a" and "hoi.h5" in rejected["reason"]
    root = zarr.open_group(str(output), mode="r")
    assert root.attrs["source_episodes"] == ["episode_c"]
    np.testing.assert_array_equal(root["meta/episode_ends"][:], [2])
    np.testing.assert_array_equal(root["data/object_pointcloud"][:, 0, 0], np.array([0.2, 0.3], dtype="f4"))
    check_published(paths, run_export(paths))


@pytest.mark.parametrize("failure", ["progress_close", "summary"])
def test_cli_reports_success_when_final_output_fails(paths, monkeypatch, caplog, failure):
    source, target = paths

    class Terminal(io.StringIO):
        def write(self, data):
            if target.exists() and (failure == "progress_close" or str(target) in data):
                raise BrokenPipeError("closed progress terminal")
            return super().write(data)

    monkeypatch.setattr("dexmani_real.utils.log.configure_logging", lambda: None)
    monkeypatch.setattr(cli, "sys", SimpleNamespace(stderr=Terminal()))
    assert cli.main([str(source), "--output", str(target), "--fields", "action"]) == 0
    assert str(target) in caplog.text and "closed progress terminal" in caplog.text
    root = zarr.open_group(str(target), mode="r")
    np.testing.assert_array_equal(root["meta/episode_ends"][:], [2, 3, 5])
    assert root.attrs["source_episodes"] == ["episode_a", "episode_a", "episode_c"]


def test_export_without_callback_and_no_overwrite(paths):
    result = run_export(paths)
    assert result["rejected_episodes"] == []
    with pytest.raises(FileExistsError):
        run_export(paths)
    check_published(paths, result)


def test_cli_close_failure_preserves_publish_error(paths, monkeypatch):
    source, target = paths
    progress = Mock(n=0)
    progress.close.side_effect = BrokenPipeError("terminal closed")
    error = OSError(errno.EIO, "publication failed")
    monkeypatch.setattr("dexmani_real.utils.log.configure_logging", lambda: None)
    monkeypatch.setattr(cli, "tqdm", Mock(return_value=progress))
    monkeypatch.setattr(export, "publish", Mock(side_effect=error))
    with pytest.raises(OSError) as caught:
        cli.main([str(source), "--output", str(target), "--fields", "action"])
    assert caught.value is error
    progress.close.assert_called_once()
    check_unpublished(target)


def test_final_progress_failure_reports_published_result(paths, caplog):
    calls = []

    def progress(done, total):
        calls.append((done, total))
        if done == total:
            raise BrokenPipeError("progress sink closed")

    with caplog.at_level(logging.WARNING, logger=export.__name__):
        result = run_export(paths, progress)
    assert calls == [(0, 2), (1, 2), (2, 2)]
    check_published(paths, result)
    assert result["rejected_episodes"] == []
    assert str(paths[1]) in caplog.text and "progress sink closed" in caplog.text


def test_prepublication_progress_failure(paths):
    def progress(done, total):
        if done == 1:
            raise BrokenPipeError("progress sink closed")

    with pytest.raises(BrokenPipeError):
        run_export(paths, progress)
    check_unpublished(paths[1])


@pytest.mark.parametrize("signal", [KeyboardInterrupt, SystemExit, CancelledError])
def test_final_progress_propagates_cancellation(paths, signal):
    def progress(done, total):
        if done == total:
            raise signal()

    with pytest.raises(signal):
        run_export(paths, progress)
    assert zarr.open_group(str(paths[1]), mode="r")["meta/episode_ends"][-1] == 5


@pytest.mark.parametrize("code", [errno.EACCES, errno.EIO, None])
def test_input_system_error_aborts_export(paths, monkeypatch, code):
    error = OSError("unknown input failure") if code is None else OSError(code, "input failure")
    original = h5py.File

    def open_file(path, mode):
        if path.parent.name == "episode_c":
            raise error
        return original(path, mode)

    monkeypatch.setattr(h5py, "File", open_file)
    with pytest.raises(OSError) as caught:
        run_export(paths)
    assert caught.value is error
    check_unpublished(paths[1])


@pytest.mark.parametrize("stage", ["write", "publish"])
def test_output_failure_aborts_export(paths, monkeypatch, stage):
    error = OSError(errno.ENOSPC if stage == "write" else errno.EIO, f"{stage} failure")
    if stage == "write":
        write = zarr.Array.__setitem__

        def fail_second_append(array, key, values):
            if array.path == "data/action" and key.start > 0:
                raise error
            write(array, key, values)

        monkeypatch.setattr(zarr.Array, "__setitem__", fail_second_append)
    else:
        monkeypatch.setattr(export, "publish", Mock(side_effect=error))
    progress = Mock()
    with pytest.raises(OSError) as caught:
        run_export(paths, progress)
    assert caught.value is error
    assert all(done < total for (done, total), kwargs in progress.call_args_list)
    check_unpublished(paths[1])
