import errno
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import zarr
from av.error import EOFError as VideoEOFError
from av.error import InvalidDataError

from dexmani_real.config.real import RealConfig
from dexmani_real.data.export import ExportConfig, export_zarr, raw_input
from dexmani_real.data.raw import RawDataError
from dexmani_real.data.raw_reader import RawReader
from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.deployment.policy_inputs import ObservationBuilder
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.replay.trajectory import load_trajectory
from dexmani_real.robot.commands import CommandSubmission, HandWrite, RobotCommand
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.observation import Observation


def observation(i):
    stamp = 1_000_000_000 + i * 50_000_000
    arm = np.zeros(1, dtype=ARM_STATE_DTYPE)
    hand = np.zeros(1, dtype=HAND_STATE_DTYPE)
    arm["timestamp_ns"] = hand["timestamp_ns"] = stamp
    hand["tactile_aggregate_timestamp_ns"] = hand["tactile_dense_timestamp_ns"] = stamp
    arm["qpos"] = hand["qpos"] = 0.1 * i
    camera = {
        "rgb": np.zeros((16, 16, 3), dtype=np.uint8), "depth": np.full((16, 16), 500, dtype=np.uint16),
        "timestamp_ns": stamp, "ring_sequence": i + 1,
    }
    return Observation(arm, hand, camera, None, None, stamp + 10, stamp + 5)


def submitted(row, target):
    stamp = row.observation_timestamp_ns
    return CommandSubmission(stamp, stamp + 100, target, stamp + 100, stage="complete",
                             arm_published_ns=stamp + 1, hand_confirmed=True, hand_writes=[HandWrite(stamp + 2, 0)])


@pytest.fixture
def recording(tmp_path):
    runtime = RealConfig()
    device = SimpleNamespace(crc_counts={}, tactile_reset_metadata={}, tactile_calibration_metadata={})
    recorder = EpisodeRecorder(tmp_path, control_hz=20, hand=device)
    color = CameraIntrinsics(16, 16, 95, 95, 8, 8, "distortion.none", (0,) * 5)
    camera = CameraSnapshot("test", color, 0.001, np.eye(4))
    recorder.start(task_label="offline", collection_source="policy_rollout", camera_snapshot=camera,
                   effective_parameters={}, episode_index=1)
    rows = [observation(i) for i in range(3)]
    q = np.array(runtime.arm.home_qpos)
    targets = [RobotCommand(q, runtime.hand.home_qpos_rad), RobotCommand(q + 0.01, runtime.hand.home_qpos_rad)]
    first = submitted(rows[0], targets[0])
    try:
        recorder.append(rows[0], first)
        recorder.append(rows[1])
        recorder.mark_gap()
        recorder.append(rows[2], submitted(rows[2], targets[1]))
    finally:
        completion = recorder.finish(save=True, reason="operator")
    assert completion.error is None and completion.raw["status"] == "published"
    return tmp_path / "episode_001", rows, targets


def test_recorder_rejects_partial_or_unacknowledged_submissions_before_enqueue(tmp_path):
    cfg = RealConfig()
    row = observation(0)
    receipt = submitted(row, RobotCommand(cfg.arm.home_qpos, cfg.hand.home_qpos_rad))
    recorder = EpisodeRecorder(tmp_path, control_hz=20, hand=SimpleNamespace())
    with pytest.raises(ValueError, match="complete"):
        recorder.append(row, replace(receipt, stage="hand_submission", hand_confirmed=False))
    with pytest.raises(ValueError, match="timing"):
        recorder.append(row, replace(receipt, hand_writes=[]))
    assert recorder.queue.empty() and recorder.pending_segment_start


def test_raw_publication_replay_and_training_actions(tmp_path, recording):
    runtime = RealConfig()
    episode, rows, targets = recording
    with RawReader(episode) as reader:
        rows_ns = reader.read_timing(source_clocks=["arm_ns", "hand_ns", "camera_ns"])
        np.testing.assert_array_equal(rows_ns["camera_ns"], [row.camera["timestamp_ns"] for row in rows])
        assert np.isnan(reader.read_action_targets(rows_ns)[1]).all()
        assert len(list(reader.iter_rgb_frames(rows_ns))) == 3
    replay = load_trajectory(episode, runtime, segment=1)
    np.testing.assert_array_equal(replay.action_arm_joint[0], targets[1].arm_qpos)
    with pytest.raises(ValueError, match="submitted target at row 1"):
        load_trajectory(episode, runtime, segment=0)
    target = tmp_path / "test.zarr"
    export_zarr(episode, target, fields=("joint_state", "action"), processing=ExportConfig())
    store = zarr.open_group(str(target), mode="r")
    np.testing.assert_array_equal(store["meta/episode_ends"][:], [2, 3])
    assert store.attrs["source_episodes"] == [episode.name, episode.name]
    actions = [np.r_[command.arm_qpos, command.hand_qpos] for command in targets]
    np.testing.assert_allclose(store["data/action"][:], [actions[0], actions[0], actions[1]])
    builder = ObservationBuilder(SimpleNamespace(observation_fields=("joint_state",)), runtime)
    live = builder.build([builder.project(row) for row in rows])["joint_state"]
    np.testing.assert_array_equal(live, store["data/joint_state"][:])


def test_policy_dataset_reads_all_exported_fields(tmp_path, recording):
    from dexmani_real.config.perception import HOI_NUM_POINTS
    from dexmani_real.data.export import FIELD_INPUTS
    from dexmani_real.data.hoi_annotations import write_hoi
    from dexmani_real.data.raw import CAMERA_TIMING_FIELDS

    pytest.importorskip("dexmani_policy")
    from dexmani_policy.datasets.demonstration import DemonstrationDataset
    from dexmani_policy.datasets.episode_store import EpisodeStore
    episode, rows, _ = recording
    with RawReader(episode) as reader:
        timing = reader["timing/rows"].fields(CAMERA_TIMING_FIELDS)[:]
    template = {
        "object_names": np.array(["object"]), "offsets": np.array([0, HOI_NUM_POINTS]),
        "points_local": np.linspace(0.001, 0.1, HOI_NUM_POINTS * 3, dtype=np.float32).reshape(-1, 3),
    }
    write_hoi(episode / "hoi.h5", template, np.tile(np.eye(4), (len(rows), 1, 1, 1)), np.eye(4),
              camera_timing=timing, quality=[[{}] for _ in rows], tracking_config={},
              object_valid=np.ones((len(rows), 1), dtype=bool))
    processing = ExportConfig(pointcloud=replace(RealConfig().pointcloud, remove_table=False,
                                                  workspace=(-1, -1, 0, 1, 1, 1)))
    path = tmp_path / "all_fields.zarr"
    export_zarr(episode, path, processing=processing)
    store = EpisodeStore(path, keys=tuple(FIELD_INPUTS))
    store.validate_fields(dict.fromkeys(FIELD_INPUTS), np.ones(store.n_episodes, dtype=bool))
    np.testing.assert_array_equal(store.episode_ends, [2, 3])
    for key in ("action", "action_ee"):
        dataset = DemonstrationDataset(path, sensor_modalities=["joint_state"], action_key=key,
                                       obs_horizon=1, horizon=2)
        sample = dataset[0]
        np.testing.assert_array_equal(sample["action"].numpy(), store[key][:2])
        np.testing.assert_array_equal(sample["obs"]["joint_state"][0].numpy(), store["joint_state"][0])


def test_replay_reports_operational_limit_with_raw_row_and_joint(recording):
    import h5py

    episode, _, _ = recording
    with h5py.File(episode / "data.h5", "r+") as data:
        data["action_hand_joint_target"][2, 4] = 3.0
    with pytest.raises(ValueError, match="row 2: right_hand_index_joint1"):
        load_trajectory(episode, RealConfig(), segment=1)


@pytest.mark.parametrize("error", [
    KeyError("hand_qpos"), ValueError("invalid camera metadata"), FileNotFoundError("data.h5"),
    InvalidDataError(1, "invalid video"), VideoEOFError(1, "truncated video"),
    OSError("file signature not found"), OSError("Can't read data: inflate() failed"),
])
def test_raw_input_classifies_bad_input(error):
    with pytest.raises(RawDataError) as caught, raw_input():
        raise error
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("error", [
    RawDataError("invalid row"), PermissionError(errno.EACCES, "file signature not found"),
    OSError(errno.ENOSPC, "disk full"), OSError("unrecognized I/O error"), RuntimeError("unexpected"),
])
def test_raw_input_preserves_original_exception(error):
    with pytest.raises(type(error)) as caught, raw_input():
        raise error
    assert caught.value is error


@pytest.mark.parametrize("bad_input", ["hdf5", "mp4", "distortion"])
def test_export_rejects_corrupt_episode_without_leaking_rows(tmp_path, recording, monkeypatch, bad_input):
    import shutil

    import h5py

    episode, rows, _ = recording
    invalid = tmp_path / "episode_000"
    shutil.copytree(episode, invalid)
    if bad_input == "distortion":
        with h5py.File(invalid / "data.h5", "r+") as data:
            data["meta"].attrs["camera_color_distortion_model"] = "unsupported"
    else:
        with (invalid / ("data.h5" if bad_input == "hdf5" else "rgb.mp4")).open("r+b") as file:
            file.truncate(64)
    damaged = tmp_path / "episode_002"
    shutil.copytree(episode, damaged)
    with h5py.File(damaged / "data.h5", "r+") as data:
        data["arm_qpos"][:] = 0.5
        data["action_hand_joint_target"][2, 0] = np.nan
    # Two blocks from the last episode have already been written when its final target fails validation.
    monkeypatch.setattr("dexmani_real.data.export.MAX_BATCH_FRAMES", 1)
    output = tmp_path / "selected.zarr"
    results = export_zarr(tmp_path, output, fields=("joint_state", "action", "rgb"), processing=ExportConfig())
    assert results["total_frames"] == 3
    assert [r["episode"] for r in results["rejected_episodes"]] == [invalid.name, damaged.name]
    group = zarr.open_group(str(output), mode="r")
    np.testing.assert_array_equal(group["meta/episode_ends"][:], [2, 3])
    assert all(len(array) == 3 for _, array in group["data"].arrays())
    assert group.attrs["source_episodes"] == [episode.name, episode.name]
    np.testing.assert_allclose(group["data/joint_state"][:, :7], [row.arm["qpos"][0] for row in rows])


@pytest.mark.parametrize("operation,fields", [
    ("zarr.Array.__setitem__", ("joint_state",)),
    ("dexmani_real.data.export.PointCloudProcessor.process", ("point_cloud",)),
    ("dexmani_real.data.export.camera_features", ("camera_extrinsic",)),
    ("dexmani_real.geometry.camera.CameraIntrinsics.matrix", ("rgb", "camera_intrinsic")),
    ("dexmani_real.data.export.init_undistort_maps", ("rgb",)),
])
def test_export_propagates_computation_and_write_errors_and_cleans_staging(
    tmp_path, recording, monkeypatch, operation, fields,
):
    episode, _, _ = recording
    error = ValueError(f"failure in {operation}")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(operation, fail)
    output = tmp_path / "failed.zarr"
    processing = ExportConfig(pointcloud=replace(RealConfig().pointcloud, remove_table=False))
    with pytest.raises(ValueError) as caught:
        export_zarr(episode, output, fields=fields, processing=processing)
    assert caught.value is error
    assert not output.exists() and not list(tmp_path.glob(".failed.zarr.tmp-*"))


def test_policy_preserves_recorded_prefix_when_raw_camera_is_lost(tmp_path):
    from multiprocessing import get_context
    from time import monotonic_ns

    from dexmani_real.config.deployment import ExecutionConfig
    from dexmani_real.deployment.rollout import Rollout
    from dexmani_real.ipc.sensors import SensorChannels
    from dexmani_real.robot.system import RobotState
    from dexmani_real.runtime.state import SessionState

    cfg = replace(RealConfig(), execution=ExecutionConfig(control_dt_s=0.05, action_steps=2, prefetch_steps=1))
    state = SessionState()
    row = observation(0)
    channels = SensorChannels(get_context("spawn"), camera=replace(cfg.camera, width=16, height=16))

    def read_state():
        arm, hand = row.arm.copy(), row.hand.copy()
        arm["timestamp_ns"] = hand["timestamp_ns"] = monotonic_ns()
        return RobotState(arm, hand)

    info = SimpleNamespace(n_obs_steps=2, future_steps=4, observation_fields=("joint_state",))
    trial = Rollout(state, cfg, info, episode_cancel_epoch=state.motion.cancel_epoch,
                    robot=SimpleNamespace(read_state=read_state, hand_config=cfg.hand),
                    sensors=SimpleNamespace(channels=channels), observations=ObservationBuilder(info, cfg),
                    solver=None, model=None, max_duration_s=1, index=1, output_dir=tmp_path,
                    record_raw=True, effective_parameters={})
    device = SimpleNamespace(crc_counts={}, tactile_reset_metadata={}, tactile_calibration_metadata={})
    recorder = trial.recording.recorder = EpisodeRecorder(tmp_path, control_hz=20, hand=device)
    color = CameraIntrinsics(16, 16, 95, 95, 8, 8, "distortion.none", (0,) * 5)
    recorder.start(task_label="offline", collection_source="policy_rollout",
                   camera_snapshot=CameraSnapshot("test", color, 0.001, None), effective_parameters={})
    try:
        recorder.append(row, submitted(row, RobotCommand(cfg.arm.home_qpos, cfg.hand.home_qpos_rad)))
        trial.scheduler.started_ns = monotonic_ns()
        trial.step_control()
    finally:
        result = recorder.finish(save=True, reason=trial.result.termination_reason)
    assert state.motion.stop_signal.is_set() and result.error is None
    with RawReader(result.raw["path"]) as reader:
        assert reader.num_frames == 1
        assert reader.meta["recording_truncated_reason"] == "camera_source_unavailable"
