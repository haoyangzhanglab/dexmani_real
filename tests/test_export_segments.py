import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py
import numpy as np
import zarr

from dexmani_real.config.perception import HOI_NUM_POINTS, PointCloudConfig
from dexmani_real.data.export import FIELD_INPUTS, ExportConfig, export_zarr
from dexmani_real.data.hoi import write_hoi
from dexmani_real.data.raw import (
    ACTION_TARGET_FIELDS,
    CAMERA_TIMING_FIELDS,
    RawWriter,
    camera_metadata,
)
from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.robot.commands import RobotCommand
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.observation import Observation


class ExportSegmentTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.episode = self.root / "episode_0"
        self.episode.mkdir()
        self.transform = np.eye(4)
        self.transform[0, 3] = 0.4
        self.processing = ExportConfig(pointcloud=PointCloudConfig(remove_table=False))
        intrinsics = CameraIntrinsics(16, 16, 100, 100, 7.5, 7.5, "none", (0,) * 5)
        snapshot = CameraSnapshot("test", intrinsics, 0.001, self.transform)
        recorder = EpisodeRecorder(self.root, control_hz=20, hand=None)
        writer = RawWriter(self.episode, control_hz=20)
        try:
            writer.open({
                "task_label": "test", "collection_source": "policy_rollout",
                **camera_metadata(snapshot),
            })
            for i, target in enumerate((None, 1, None, None, 2, None)):
                if i == 3:
                    recorder.mark_gap()
                stamp = (i + 1) * 50_000_000
                arm, hand = np.zeros(1, dtype=ARM_STATE_DTYPE), np.zeros(1, dtype=HAND_STATE_DTYPE)
                arm["timestamp_ns"] = hand["timestamp_ns"] = stamp
                hand["tactile_aggregate_timestamp_ns"] = hand["tactile_dense_timestamp_ns"] = stamp
                camera = {
                    "timestamp_ns": stamp, "ring_sequence": i + 1,
                    "depth": np.full((16, 16), 500, np.uint16), "rgb": np.zeros((16, 16, 3), np.uint8),
                }
                row = Observation(arm, hand, camera, None, None, stamp, control_timestamp_ns=stamp)
                command = None if target is None else RobotCommand(np.full(7, target), np.full(12, target))
                recorder.append(row, command)
            while not recorder.queue.empty():
                writer.append_frame(*recorder.queue.get_nowait())
            writer.finish("complete", xhand_crc_counts={})
        finally:
            writer.close()

    def add_hoi(self):
        with h5py.File(self.episode / "data.h5") as f:
            timing = f["timing/rows"].fields(CAMERA_TIMING_FIELDS)[:]
        write_hoi(
            self.episode / "hoi.h5",
            {"object_names": ["cube"], "points_local": np.ones((HOI_NUM_POINTS, 3), np.float32),
             "offsets": [0, HOI_NUM_POINTS]},
            np.broadcast_to(np.eye(4), (len(timing), 1, 4, 4)), self.transform,
            camera_timing=timing, object_valid=np.ones((len(timing), 1), bool),
            quality=[[{}] for _ in timing], tracking_config={},
        )

    def test_default_export_with_full_and_mixed_hoi_coverage(self):
        self.add_hoi()
        second = shutil.copytree(self.episode, self.root / "episode_1")
        for all_have_hoi in (True, False):
            if not all_have_hoi:
                (second / "hoi.h5").unlink()
            dest = self.root / f"default_{all_have_hoi}.zarr"
            result = export_zarr(self.root, dest, processing=self.processing)
            data = zarr.open_group(str(dest), mode="r")["data"]
            expected = set(FIELD_INPUTS) if all_have_hoi else set(FIELD_INPUTS) - {"object_pointcloud"}
            self.assertEqual(set(data.array_keys()), expected)
            self.assertTrue(all(a.shape[0] == 8 for _, a in data.arrays()))
            self.assertEqual(result["rejected_episodes"], [])

    @patch("dexmani_real.data.export.MAX_BATCH_FRAMES", 2)
    def test_late_invalid_cloud_rolls_back_every_field_and_source_segment(self):
        self.add_hoi()
        bad = shutil.copytree(self.episode, self.root / "episode_1")
        with h5py.File(bad / "hoi.h5", "r+") as f:
            f["object_pointcloud"][2] = 0  # validity flag is still true, row 3 is valid
        dest = self.root / "rollback.zarr"
        result = export_zarr(self.root, dest, processing=self.processing)
        group = zarr.open_group(str(dest), mode="r")
        rejected = [{"episode": bad.name, "reason": "canonical object_pointcloud: all XYZ are zero at row 2"}]
        self.assertEqual(result["rejected_episodes"], rejected)
        self.assertEqual(group.attrs["rejected_episodes"], rejected)
        self.assertEqual(group.attrs["source_episodes"], [self.episode.name] * 2)
        self.assertEqual(group.attrs["source_row_ranges"], [[0, 2], [2, 4]])
        self.assertEqual(set(group["data"].array_keys()), set(FIELD_INPUTS))
        for _, array in group["data"].arrays():
            self.assertEqual(array.shape[0], 4)
        np.testing.assert_array_equal(group["meta/episode_ends"][:], [2, 4])

    def test_each_segment_holds_its_own_submitted_target(self):
        dest = self.root / "actions.zarr"
        export_zarr(self.episode, dest, fields=["action"], processing=ExportConfig())
        group = zarr.open_group(str(dest), mode="r")
        with h5py.File(self.episode / "data.h5") as f:
            np.testing.assert_array_equal(f["timing/segment_starts"][:], [0, 2])
        np.testing.assert_array_equal(group["meta/episode_ends"][:], [2, 4])
        expected = np.broadcast_to(np.asarray([1, 1, 2, 2])[:, None], (4, 19))
        np.testing.assert_array_equal(group["data/action"][:], expected)

    @patch("dexmani_real.data.export.MAX_BATCH_FRAMES", 2)
    def test_first_rejection_leaves_no_rows_or_metadata_for_next_source(self):
        self.add_hoi()
        good = shutil.copytree(self.episode, self.root / "episode_1")
        with h5py.File(self.episode / "hoi.h5", "r+") as f:
            f["object_pointcloud"][2] = 0
        dest = self.root / "clouds.zarr"
        fields = ["object_pointcloud"]
        with self.assertRaisesRegex(ValueError, "all Raw episodes rejected"):
            export_zarr(self.episode, dest, fields=fields, processing=self.processing)
        self.assertFalse(dest.exists())
        export_zarr(self.root, dest, fields=fields, processing=self.processing)
        group = zarr.open_group(str(dest), mode="r")
        self.assertEqual(group.attrs["source_episodes"], [good.name, good.name])
        self.assertEqual(group.attrs["rejected_episodes"][0]["episode"], self.episode.name)
        np.testing.assert_array_equal(group["meta/episode_ends"][:], [2, 4])
        with h5py.File(good / "hoi.h5") as f:
            np.testing.assert_array_equal(group["data/object_pointcloud"][:], f["object_pointcloud"][:])

    def test_missing_segment_start_is_rejected_only_for_actions(self):
        with h5py.File(self.episode / "data.h5", "r+") as f:
            for name in ACTION_TARGET_FIELDS:
                f[name][2] = np.nan
        dest = self.root / "export.zarr"
        with self.assertRaisesRegex(ValueError, "segment start row 2"):
            export_zarr(self.episode, dest, fields=["action"], processing=ExportConfig())
        result = export_zarr(self.episode, dest, fields=["joint_state"], processing=ExportConfig())
        self.assertEqual(result["total_frames"], 4)
        self.assertEqual(result["rejected_episodes"], [])
