"""覆盖 Canonical 导出的整条拒绝、段边界与发布失败。"""

import errno
import json

import h5py
import numpy as np
import pytest
import zarr

from dexmani_real.data.export import MAX_BATCH_FRAMES, ExportConfig, export_zarr
from dexmani_real.data.raw import (
    ACTION_TARGET_FIELDS,
    ARM_ACTION_SEMANTICS,
    TIMING_ROW_DTYPE,
)
from dexmani_real.robot.model import (
    ARM_DOF,
    HAND_DOF,
    XARM7_JOINT_NAMES,
    XHAND_SDK_JOINT_NAMES,
)


def write_episode(path, joint_state, *, control_hz=10, segment_starts=(0,), actions=None):
    path.mkdir(parents=True)
    timing = np.zeros(len(joint_state), dtype=TIMING_ROW_DTYPE)
    timing["control_ns"] = (np.arange(len(timing)) + 1) * round(1e9 / control_hz)
    for name in ("arm_ns", "hand_ns", "observation_ns"):
        timing[name] = timing["control_ns"]
    with h5py.File(path / "data.h5", "w") as data:
        data.create_group("meta").attrs.update(
            task_label="export_test", termination_reason="operator", control_hz=control_hz,
            joint_units="rad", arm_joint_names=json.dumps(XARM7_JOINT_NAMES),
            hand_joint_names=json.dumps(XHAND_SDK_JOINT_NAMES), arm_action_semantics=ARM_ACTION_SEMANTICS,
        )
        data["timing/rows"] = timing
        data["timing/segment_starts"] = np.array(segment_starts, dtype=np.int64)
        data["arm_qpos"] = joint_state[:, :ARM_DOF]
        data["hand_qpos"] = joint_state[:, ARM_DOF:]
        if actions is not None:
            arm, hand = ACTION_TARGET_FIELDS
            data[arm] = actions[:, :ARM_DOF]
            data[hand] = actions[:, ARM_DOF:]


@pytest.mark.parametrize("prior_good", [False, True], ids=["first_rejected", "middle_rejected"])
def test_export_rejects_whole_episode_after_partial_write(tmp_path, prior_good):
    source = tmp_path / "raw"
    width = ARM_DOF + HAND_DOF
    first = np.arange(3 * width, dtype=np.float64).reshape(3, width)
    last = np.arange(100, 100 + 2 * width, dtype=np.float64).reshape(2, width)
    if prior_good:
        write_episode(source / "episode_0", first, segment_starts=(0, 2))
    # 前面至少有一个有效块，最后一行失败时不得保留本条示教的任何行。
    rejected = np.full((MAX_BATCH_FRAMES + 1, width), 99.0)
    rejected[-1, 0] = np.nan
    write_episode(source / "episode_1", rejected, control_hz=10 if prior_good else 8)
    write_episode(source / "episode_2", last)

    target = tmp_path / "canonical.zarr"
    result = export_zarr(source, target, processing=ExportConfig(), fields=("joint_state",))
    root = zarr.open_group(str(target), mode="r")
    assert root.attrs["dt"] == pytest.approx(0.1)
    expected_sources = ["episode_0", "episode_0", "episode_2"] if prior_good else ["episode_2"]
    expected_ranges = [[0, 2], [2, 3], [0, 2]] if prior_good else [[0, 2]]
    expected_rows = np.concatenate((first, last)) if prior_good else last
    assert root.attrs["source_episodes"] == expected_sources
    assert root.attrs["source_row_ranges"] == expected_ranges
    np.testing.assert_array_equal(root["meta/episode_ends"][:], [2, 3, 5] if prior_good else [2])
    np.testing.assert_array_equal(root["data/joint_state"][:], expected_rows)
    [failure] = result["rejected_episodes"]
    assert failure["episode"] == "episode_1"
    assert f"at row {MAX_BATCH_FRAMES}" in failure["reason"]


def test_export_with_no_accepted_episode_leaves_no_store(tmp_path):
    source = tmp_path / "raw"
    joint_state = np.full((1, ARM_DOF + HAND_DOF), np.nan)
    write_episode(source / "episode_0", joint_state)
    target = tmp_path / "canonical.zarr"

    with pytest.raises(ValueError, match="all Raw episodes rejected.*episode_0"):
        export_zarr(source, target, processing=ExportConfig(), fields=("joint_state",))
    assert sorted(tmp_path.iterdir()) == [source]


def test_export_propagates_output_write_error(tmp_path, monkeypatch):
    source = tmp_path / "raw"
    write_episode(source / "episode_0", np.zeros((1, ARM_DOF + HAND_DOF)))
    target = tmp_path / "canonical.zarr"
    failure = OSError(errno.ENOSPC, "write failed")

    def fail_write(*_args):
        raise failure

    monkeypatch.setattr(zarr.Array, "__setitem__", fail_write)
    with pytest.raises(OSError) as raised:
        export_zarr(source, target, processing=ExportConfig(), fields=("joint_state",))
    assert raised.value is failure
    assert sorted(tmp_path.iterdir()) == [source]


def test_export_holds_action_within_each_segment(tmp_path):
    source = tmp_path / "episode_0"
    width = ARM_DOF + HAND_DOF
    measured = np.arange(8 * width, dtype=np.float64).reshape(8, width)
    actions = np.full_like(measured, np.nan)
    actions[1] = 1000
    actions[6] = 2000
    write_episode(source, measured, segment_starts=(0, 3, 5), actions=actions)

    target = tmp_path / "canonical.zarr"
    export_zarr(source, target, processing=ExportConfig(), fields=("action",))
    root = zarr.open_group(str(target), mode="r")
    expected = np.stack((
        measured[0], actions[1], actions[1], measured[3], measured[3], measured[5], actions[6], actions[6],
    ))
    np.testing.assert_array_equal(root["data/action"][:], expected)
    np.testing.assert_array_equal(root["meta/episode_ends"][:], [3, 5, 8])


def test_replay_reads_selected_original_targets_and_rejects_missing_targets(tmp_path):
    from dexmani_real.config.real import RealConfig
    from dexmani_real.replay.trajectory import load_trajectory

    runtime = RealConfig()
    source = tmp_path / "episode_0"
    target = np.r_[runtime.arm.home_qpos, runtime.hand.qpos_min_rad]
    actions = np.tile(target, (3, 1))
    actions[0] = np.nan
    actions[2, 0] += .001
    write_episode(source, np.zeros_like(actions), actions=actions, segment_starts=(0, 1))
    with pytest.raises(ValueError, match="select one continuous segment"):
        load_trajectory(source, runtime)
    with pytest.raises(ValueError, match="at row 0"):
        load_trajectory(source, runtime, segment=0)
    trajectory = load_trajectory(source, runtime, segment=1)
    assert trajectory.raw_start_row == 1
    np.testing.assert_array_equal(trajectory.action_arm_joint, actions[1:, :ARM_DOF])
    np.testing.assert_array_equal(trajectory.action_hand_joint, actions[1:, ARM_DOF:])
