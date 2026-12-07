import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import zarr

from dexmani_real.data.export import ExportConfig, export_zarr
from dexmani_real.data.raw import ACTION_TARGET_FIELDS, RawWriter
from dexmani_real.data.recorder import EpisodeRecorder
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
        recorder = EpisodeRecorder(self.root, control_hz=20, hand=None)
        writer = RawWriter(self.episode, control_hz=20)
        try:
            writer.open({
                "task_label": "test", "collection_source": "policy_rollout",
                "camera_color_width": 16, "camera_color_height": 16,
            })
            for i, target in enumerate((None, 1, None, None, 2, None)):
                if i == 3:
                    recorder.mark_gap()
                stamp = (i + 1) * 50_000_000
                arm, hand = np.zeros(1, dtype=ARM_STATE_DTYPE), np.zeros(1, dtype=HAND_STATE_DTYPE)
                arm["timestamp_ns"] = hand["timestamp_ns"] = stamp
                camera = {
                    "timestamp_ns": stamp, "ring_sequence": i + 1,
                    "depth": np.zeros((16, 16), np.uint16), "rgb": np.zeros((16, 16, 3), np.uint8),
                }
                row = Observation(arm, hand, camera, None, None, stamp, control_timestamp_ns=stamp)
                command = None if target is None else RobotCommand(np.full(7, target), np.full(12, target))
                recorder.append(row, command)
            while not recorder.queue.empty():
                writer.append_frame(*recorder.queue.get_nowait())
            writer.finish("complete", xhand_crc_counts={})
        finally:
            writer.close()

    def test_each_segment_holds_its_own_submitted_target(self):
        dest = self.root / "actions.zarr"
        export_zarr(self.episode, dest, fields=["action"], processing=ExportConfig())
        group = zarr.open_group(str(dest), mode="r")
        np.testing.assert_array_equal(group["meta/episode_ends"][:], [2, 4])
        expected = np.broadcast_to(np.asarray([1, 1, 2, 2])[:, None], (4, 19))
        np.testing.assert_array_equal(group["data/action"][:], expected)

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
