import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import h5py
import numpy as np
import zarr

from dexmani_real.config.perception import HOI_NUM_POINTS, PointCloudConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.data.export import FIELD_INPUTS, ExportConfig, export_zarr
from dexmani_real.data.hoi_annotations import write_hoi
from dexmani_real.data.raw import (
    ACTION_TARGET_FIELDS,
    CAMERA_TIMING_FIELDS,
    camera_metadata,
)
from dexmani_real.data.raw_reader import RawReader
from dexmani_real.data.raw_writer import RawWriter
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.geometry.kinematics import ArmFK
from dexmani_real.geometry.pose import encode_eef_pose
from dexmani_real.replay.trajectory import load_trajectory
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
        self.transform = np.eye(4)
        self.transform[0, 3] = 0.4
        self.processing = ExportConfig(pointcloud=PointCloudConfig(remove_table=False))
        self.write_episode(self.episode, (1, None, 2, None), [2, 3, 5, 6])

    def write_episode(self, episode, targets, sequences, *, action_timing=None):
        episode.mkdir()
        intrinsics = CameraIntrinsics(16, 16, 100, 100, 7.5, 7.5, "none", (0,) * 5)
        snapshot = CameraSnapshot("test", intrinsics, 0.001, self.transform)
        writer = RawWriter(episode, control_hz=20)
        try:
            writer.open({
                "task_label": "test", "collection_source": "policy_rollout",
                **camera_metadata(snapshot),
            })
            for i, (target, sequence) in enumerate(zip(targets, sequences, strict=True)):
                stamp = (i + 1) * 50_000_000
                if i == 0 or sequence != sequences[i - 1]:
                    camera_stamp = stamp
                arm, hand = np.zeros(1, dtype=ARM_STATE_DTYPE), np.zeros(1, dtype=HAND_STATE_DTYPE)
                arm["qpos"] = i / 100
                arm["timestamp_ns"] = hand["timestamp_ns"] = stamp
                hand["tactile_aggregate_timestamp_ns"] = hand["tactile_dense_timestamp_ns"] = stamp
                camera = {
                    "timestamp_ns": camera_stamp, "ring_sequence": sequence,
                    "depth": np.full((16, 16), 500 + sequence, np.uint16),
                    "rgb": np.full((16, 16, 3), 20 * sequence, np.uint8),
                }
                row = Observation(arm, hand, camera, None, None, stamp, control_timestamp_ns=stamp)
                command = None if target is None else RobotCommand(np.full(7, target), np.full(12, target))
                timing = (stamp + 1, stamp + 3) if command is not None else (0, 0)
                writer.append_frame(row, command, segment_start=i in (0, 2),
                                    action_timing=timing if action_timing is None else action_timing)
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
            group = zarr.open_group(str(dest), mode="r")
            data = group["data"]
            metadata = group.attrs["data_processing"]
            self.assertEqual(metadata["point_cloud"]["xyz_unit"], "m")
            if all_have_hoi:
                self.assertEqual(metadata["object_pointcloud"], {
                    "num_points": HOI_NUM_POINTS, "joint_state_source": "raw_observation_row",
                })
            else:
                self.assertNotIn("object_pointcloud", metadata)
            expected = set(FIELD_INPUTS) if all_have_hoi else set(FIELD_INPUTS) - {"object_pointcloud"}
            self.assertEqual(set(data.array_keys()), expected)
            self.assertTrue(all(a.shape[0] == 8 for _, a in data.arrays()))
            self.assertEqual(result["rejected_episodes"], [])

    @patch("dexmani_real.data.export.MAX_BATCH_FRAMES", 2)
    @patch("dexmani_real.data.export.PointCloudProcessor.process")
    def test_repeated_camera_sequences_across_batches_and_episodes(self, process):
        second = self.root / "episode_1"
        # 序号 6 跨 Raw 重用；在第二条 Raw 内还跨越批次和分段边界。
        self.write_episode(second, range(1, 7), [6, 6, 6, 7, 7, 8])
        shape = (self.processing.pointcloud.num_points, 6)
        process.side_effect = [np.full(shape, i, np.float32) for i in range(1, 8)]
        dest = self.root / "cached.zarr"
        export_zarr(
            self.root, dest, fields=["point_cloud", "rgb", "depth", "joint_state", "action"],
            processing=self.processing,
        )
        self.assertEqual(process.call_count, 4 + 3)
        group = zarr.open_group(str(dest), mode="r")
        clouds = group["data/point_cloud"][:]
        expected = np.array([1, 2, 3, 4, 5, 5, 5, 6, 6, 7])
        np.testing.assert_array_equal(clouds, np.broadcast_to(expected[:, None, None], (10, *shape)))
        rgb = group["data/rgb"][:]
        depth = group["data/depth"][:]
        for episode, start, end in ((self.episode, 0, 4), (second, 4, 10)):
            with RawReader(episode) as reader:
                np.testing.assert_array_equal(rgb[start:end], list(reader.iter_rgb_frames(reader.read_timing())))
                np.testing.assert_array_equal(depth[start:end], reader["depth"][:])
        for call, row in zip(process.call_args_list, [0, 1, 2, 3, 4, 7, 9], strict=True):
            np.testing.assert_array_equal(call.args[0], depth[row])
            np.testing.assert_array_equal(call.args[1], rgb[row])
        np.testing.assert_array_equal(group["meta/episode_ends"][:], [2, 4, 6, 10])
        self.assertEqual(group.attrs["source_row_ranges"], [[0, 2], [2, 4], [0, 2], [2, 6]])
        self.assertEqual(group.attrs["source_episodes"], [self.episode.name] * 2 + [second.name] * 2)
        np.testing.assert_array_equal(group["data/action"][4:, 0], np.arange(1, 7))
        np.testing.assert_allclose(group["data/joint_state"][4:, 0], np.arange(6) / 100)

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

    @patch("dexmani_real.data.export.MAX_BATCH_FRAMES", 3)
    def test_joint_and_eef_actions_hold_through_a_block_without_submissions(self):
        episode = self.root / "episode_hold"
        targets = [0.1, None, 0.2, None, None, None, None, 0.3, None]
        self.write_episode(episode, targets, range(1, len(targets) + 1))
        dest = self.root / "actions.zarr"
        export_zarr(episode, dest, fields=["action", "action_ee"], processing=self.processing)
        group = zarr.open_group(str(dest), mode="r")
        held = np.asarray([0.1, 0.1, 0.2, 0.2, 0.2, 0.2, 0.2, 0.3, 0.3])
        expected = np.broadcast_to(held[:, None], (len(held), 19))
        np.testing.assert_array_equal(group["data/action"][:], expected.astype(np.float32))
        fk = ArmFK()
        poses = encode_eef_pose(np.stack([fk.forward(q[:7]) for q in expected]))
        expected_ee = np.concatenate((poses, expected[:, 7:]), axis=1).astype(np.float32)
        np.testing.assert_array_equal(group["data/action_ee"][:], expected_ee)
        np.testing.assert_array_equal(group["meta/episode_ends"][:], [2, 9])

    @patch("dexmani_real.data.export.MAX_BATCH_FRAMES", 2)
    def test_late_invalid_action_rejects_the_whole_raw(self):
        bad = shutil.copytree(self.episode, self.root / "episode_1")
        with h5py.File(bad / "data.h5", "r+") as f:
            f["action_hand_joint_target"][3] = 0  # No submission at this row.
        dest = self.root / "actions.zarr"
        result = export_zarr(self.root, dest, fields=["action", "joint_state"], processing=self.processing)
        rejected, = result["rejected_episodes"]
        self.assertEqual(rejected["episode"], bad.name)
        self.assertIn("row 3", rejected["reason"])
        group = zarr.open_group(str(dest), mode="r")
        self.assertEqual(group.attrs["source_episodes"], [self.episode.name] * 2)
        self.assertEqual(group["data/joint_state"].shape[0], 4)
        np.testing.assert_array_equal(group["data/action"][:, 0], [1, 1, 2, 2])
        np.testing.assert_array_equal(group["meta/episode_ends"][:], [2, 4])

    def test_replay_reads_only_the_selected_segment_and_requires_a_target_per_row(self):
        cfg = RealConfig()
        arm = np.asarray(cfg.arm.home_qpos)
        hand = np.asarray(cfg.hand.home_qpos_rad)
        with self.assertRaisesRegex(ValueError, "--segment"):
            load_trajectory(self.episode, cfg)
        with h5py.File(self.episode / "data.h5", "r+") as data:
            data["action_arm_joint_target"][2] = arm
            data["action_hand_joint_target"][2] = hand
        with self.assertRaisesRegex(ValueError, "at row 3"):
            load_trajectory(self.episode, cfg, segment=1)
        with h5py.File(self.episode / "data.h5", "r+") as data:
            data["action_arm_joint_target"][3] = arm
            data["action_hand_joint_target"][3] = hand
            row = data["timing/rows"][3]
            row["action_arm_publish_ns"] = row["observation_ns"] + 1
            row["action_hand_sdk_reply_ns"] = row["observation_ns"] + 2
            data["timing/rows"][3] = row
        trajectory = load_trajectory(self.episode, cfg, segment=1)
        self.assertEqual((trajectory.raw_start_row, trajectory.control_hz), (2, 20))
        np.testing.assert_array_equal(trajectory.action_arm_joint, [arm, arm])
        np.testing.assert_array_equal(trajectory.action_hand_joint, [hand, hand])
        with h5py.File(self.episode / "data.h5", "r+") as data:
            data["action_hand_joint_target"][3, 0] = cfg.hand.qpos_max_rad[0] + 0.1
        with self.assertRaisesRegex(ValueError, "action_hand_joint_target at row 3"):
            load_trajectory(self.episode, cfg, segment=1)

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
            timing = f["timing/rows"][2]
            timing["action_arm_publish_ns"] = timing["action_hand_sdk_reply_ns"] = 0
            f["timing/rows"][2] = timing
        dest = self.root / "export.zarr"
        with self.assertRaisesRegex(ValueError, "segment start row 2"):
            export_zarr(self.episode, dest, fields=["action"], processing=ExportConfig())
        result = export_zarr(self.episode, dest, fields=["joint_state"], processing=ExportConfig())
        self.assertEqual(result["total_frames"], 4)
        self.assertEqual(result["rejected_episodes"], [])

    def test_action_timing_across_batch_flush(self):
        episode = self.root / "episode_long"
        targets = [i if i % 3 != 1 else None for i in range(41)]
        self.write_episode(episode, targets, list(range(1, 42)))
        with RawReader(episode) as reader:
            timing = reader.read_timing()
            actual = reader.read_action_targets(timing)
            for i, target in enumerate(targets):
                stamp = (i + 1) * 50_000_000
                self.assertEqual(timing["observation_ns"][i], stamp)
                self.assertEqual(timing["action_arm_publish_ns"][i], stamp + 1 if target is not None else 0)
                self.assertEqual(timing["action_hand_sdk_reply_ns"][i], stamp + 3 if target is not None else 0)
                np.testing.assert_array_equal(actual[i], np.full(19, np.nan if target is None else target))

    def test_writer_rejects_out_of_order_submission(self):
        for i, timing in enumerate(((49_999_999, 50_000_001), (50_000_002, 50_000_001))):
            with self.subTest(timing=timing), self.assertRaisesRegex(ValueError, "arm publication <= hand reply"):
                self.write_episode(self.root / f"invalid_{i}", [1], [1], action_timing=timing)

    def test_visualizer_uses_device_submission_times_and_keeps_raw_row_indices(self):
        from scripts.visualize_episode import EpisodeVisualizer

        rr = Mock()
        rr.TimeSequenceColumn.side_effect = rr.TimeNanosColumn.side_effect = lambda name, values: values
        with patch.dict("sys.modules", rerun=rr), patch("scripts.visualize_episode.episode_blueprint"), \
                patch("scripts.visualize_episode.log_camera_geometry"), patch("scripts.visualize_episode.log_series") as log:
            with RawReader(self.episode) as reader:
                viewer = EpisodeVisualizer(reader, table_plane_path=None, max_frames=3)
                with patch.object(viewer, "log_step") as log_step:
                    viewer.show()
            self.assertEqual([call.args[0] for call in log_step.call_args_list], [0, 1, 2])
            rr.disconnect.assert_called_once()
        series = {call.args[0]: call for call in log.call_args_list}
        for key, offset in [("action_arm_joint_target", 1), ("action_hand_joint_target", 3)]:
            call = series[f"action/{key}"]
            steps, times = call.kwargs["indexes"]
            np.testing.assert_array_equal(steps, [0, 2])
            np.testing.assert_array_equal(times, [offset, 100_000_000 + offset])
            np.testing.assert_array_equal(call.args[1][:, 0], [1, 2])
        np.testing.assert_array_equal(series["state/arm_qpos"].kwargs["indexes"][1], [0, 50_000_000, 100_000_000])

    def test_visualizer_updates_scene_cloud_only_on_new_camera_frames(self):
        from scripts.visualize_episode import EpisodeVisualizer

        episode = self.root / "repeated_frames"
        self.write_episode(episode, [1, None, 2, None, 3], [10, 10, 10, 11, 11])
        clouds = [np.ones((1, 6), np.float32), np.empty((0, 6), np.float32)]
        with RawReader(episode) as reader:
            viewer = EpisodeVisualizer(reader, table_plane_path=None, pointcloud_config=self.processing.pointcloud)
            with patch("scripts.visualize_episode.log_rgbd") as images, patch("scripts.visualize_episode.log_points") as points, \
                    patch.object(viewer.pointcloud_processor, "process", side_effect=clouds) as process:
                for row, rgb in enumerate(reader.iter_rgb_frames(viewer.timing)):
                    viewer.log_camera(row, rgb)
        self.assertEqual(images.call_count, 5)
        self.assertEqual([call.args[0][0, 0] for call in process.call_args_list], [510, 511])
        self.assertEqual([call.args[0] for call in points.call_args_list], ["pcd", "pcd"])
        for call, cloud in zip(points.call_args_list, clouds, strict=True):
            np.testing.assert_array_equal(call.args[1], cloud)

    def test_visualizer_validates_camera_identity_within_requested_rows(self):
        from scripts.visualize_episode import EpisodeVisualizer

        with h5py.File(self.episode / "data.h5", "r+") as f:
            timing = f["timing/rows"]
            row = timing[2]
            row["camera_sequence"] = 0
            timing[2] = row
        with RawReader(self.episode) as reader:
            viewer = EpisodeVisualizer(reader, table_plane_path=None, max_frames=2)
            self.assertEqual(viewer.frame_count, 2)
            with self.assertRaisesRegex(ValueError, "invalid camera sequence or timestamp at row 2"):
                EpisodeVisualizer(reader, table_plane_path=None)

    def test_reader_rejects_invalid_action_timing(self):
        for arm, hand, error in [(0, 5, "incomplete_action_timing"), (1, 2, "before_observation"),
                                 (50_000_002, 50_000_001, "before_arm_publication")]:
            with self.subTest(error=error):
                with h5py.File(self.episode / "data.h5", "r+") as f:
                    row = f["timing/rows"][0]
                    row["action_arm_publish_ns"], row["action_hand_sdk_reply_ns"] = arm, hand
                    f["timing/rows"][0] = row
                with RawReader(self.episode) as reader, self.assertRaisesRegex(ValueError, error + " at row 0"):
                    reader.read_timing()

    def test_reader_rejects_timestamped_missing_target(self):
        with h5py.File(self.episode / "data.h5", "r+") as f:
            f["action_hand_joint_target"][0] = np.nan
        with RawReader(self.episode) as reader, self.assertRaisesRegex(ValueError, "timing at row 0"):
            reader.read_action_targets(reader.read_timing())

    def test_device_semantics_for_joint_and_eef_exports(self):
        bad = shutil.copytree(self.episode, self.root / "episode_1")
        for field, device in [("action", "hand"), ("action_ee", "arm")]:
            key = f"{device}_action_semantics"
            with h5py.File(bad / "data.h5", "r+") as f:
                saved = f["meta"].attrs[key]
                f["meta"].attrs[key] = "other"
            dest = self.root / field
            result = export_zarr(self.root, dest, fields=[field], processing=self.processing)
            rejected, = result["rejected_episodes"]
            self.assertEqual(rejected["episode"], bad.name)
            self.assertIn(key, rejected["reason"])
            group = zarr.open_group(str(dest), mode="r")
            self.assertEqual(group.attrs["arm_action_semantics"], "q_goal_mailbox_published")
            self.assertEqual(group.attrs["hand_action_semantics"], "q_goal_sdk_write_acknowledged")
            self.assertEqual(group.attrs["action_semantics"], "held_accepted_joint_target")
            with h5py.File(bad / "data.h5", "r+") as f:
                f["meta"].attrs[key] = saved
