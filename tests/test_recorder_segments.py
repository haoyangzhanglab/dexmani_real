import json
import unittest
from queue import Queue
from unittest.mock import Mock, sentinel

import numpy as np
import pytest

from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
from dexmani_real.robot.commands import CommandSubmission, HandWrite, RobotCommand


class RecorderSegmentTests(unittest.TestCase):
    def setUp(self):
        self.recorder = EpisodeRecorder(".", control_hz=20, hand=None)
        self.command = RobotCommand(np.zeros(7), np.ones(12))
        self.submission = CommandSubmission(10, 20, self.command, arm_expires_ns=20, stage="complete", arm_published_ns=11,
                                            hand_confirmed=True, hand_writes=[HandWrite(13, 0)])

    def test_first_row_and_first_row_after_gap_wait_for_a_command(self):
        recorder = self.recorder
        for first_row in (sentinel.episode_start, sentinel.after_gap):
            self.assertIsNone(recorder.append(sentinel.waiting))
            self.assertTrue(recorder.pending_segment_start)
            self.assertTrue(recorder.queue.empty())
            self.assertIsNone(recorder.append(first_row, self.submission))
            self.assertEqual(recorder.queue.get_nowait(), (first_row, self.command, True, (11, 13)))
            self.assertFalse(recorder.pending_segment_start)
            self.assertIsNone(recorder.append(sentinel.inside_segment))
            self.assertEqual(recorder.queue.get_nowait(), (sentinel.inside_segment, None, False, (0, 0)))
            recorder.mark_gap()

    def test_queue_full_truncates_and_preserves_pending_start(self):
        recorder = self.recorder
        recorder.queue = Queue(maxsize=1)
        recorder.append(sentinel.first, self.submission)
        recorder.mark_gap()
        self.assertEqual(recorder.append(sentinel.second, self.submission), "recording_queue_full")
        self.assertEqual(recorder.recording_truncated_reason, "recording_queue_full")
        self.assertTrue(recorder.pending_segment_start)
        self.assertEqual(recorder.queue.get_nowait(), (sentinel.first, self.command, True, (11, 13)))

    def test_failed_postcheck_cannot_start_a_segment(self):
        self.submission.stage = "runtime_postcheck"
        with self.assertRaisesRegex(ValueError, "completed submission"):
            self.recorder.append(sentinel.row, self.submission)
        self.assertTrue(self.recorder.queue.empty())
        self.assertTrue(self.recorder.pending_segment_start)

    def test_quality_failure_while_waiting_truncates(self):
        issue = "camera_source_stale"
        self.assertEqual(self.recorder.append(sentinel.row, quality_issue=issue), issue)
        self.assertEqual(self.recorder.recording_truncated_reason, issue)
        self.assertTrue(self.recorder.queue.empty())
        self.assertTrue(self.recorder.pending_segment_start)

    def test_writer_error_propagates_while_waiting(self):
        self.recorder._record_error("writer", OSError("disk full"))
        with self.assertRaisesRegex(OSError, "disk full"):
            self.recorder.append(sentinel.row)


@pytest.mark.parametrize("occupied", [False, True])
def test_submission_failures_survive_discard_and_file_conflicts(tmp_path, occupied):
    hand = Mock(crc_counts={}, tactile_reset_metadata={}, tactile_calibration_metadata={})
    recorder = EpisodeRecorder(tmp_path, control_hz=20, hand=hand)
    camera = CameraSnapshot("test", CameraIntrinsics(16, 16, 100, 100, 7.5, 7.5, "none", (0,) * 5), 0.001, None)
    path = tmp_path / "episode_001.submission-failures.json"
    event = {"attempt_ns": 100, "failure_stage": "hand_write"}
    recorder.start(task_label="test", collection_source="policy_rollout", camera_snapshot=camera,
                   effective_parameters={}, episode_index=1)
    try:
        recorder.submission_failures.append(event)
        if occupied:
            path.write_bytes(b"existing record")
    finally:
        completion = recorder.finish(save=False, reason="discard")

    assert completion.raw["status"] == "not_published"
    assert set(tmp_path.iterdir()) == {path}
    if occupied:
        assert path.read_bytes() == b"existing record"
        assert completion.raw["submission_failure_path"] is None
        assert completion.raw["submission_failures"] == [event]
        assert completion.raw["submission_persistence_error"]["exception_type"] == "FileExistsError"
    else:
        assert json.loads(path.read_text()) == {
            "episode": "episode_001", "collection_source": "policy_rollout", "events": [event],
        }
        assert completion.raw["submission_failure_path"] == str(path)
        assert completion.raw["submission_persistence_error"] is None


def test_teleop_records_fresh_times_for_resubmitted_target(monkeypatch):
    from types import SimpleNamespace

    from dexmani_real.config.real import RealConfig
    from dexmani_real.runtime.state import SessionState
    from dexmani_real.teleop.loop import TeleopLoop

    monkeypatch.setattr("time.monotonic_ns", lambda: 100)
    state = SessionState()
    robot, controller = Mock(), Mock()
    loop = TeleopLoop(state, RealConfig(), robot, control_dt_ns=50, task_label="test",
                      sensors=Mock(), controller=controller, recording_dir=None, max_duration_s=None,
                      keyboard=Mock(), audio=Mock())
    recorder = loop.recording.recorder = EpisodeRecorder(".", control_hz=20, hand=None)
    loop.episode_cancel_epoch = state.motion.cancel_epoch
    loop.target_deadline_ns = loop.hold_reason = None
    loop.admit_observation = Mock(return_value=[])
    loop.check_vr_connection = Mock(return_value=True)
    result = SimpleNamespace(arm_qpos=np.zeros(7), hand_qpos=np.ones(12), rejection_reason=None)
    controller.compute_target.return_value.action = result
    timings = [(105, 108), (115, 118)]
    replies = iter(timings)

    def submit(command, **kwargs):
        timing = next(replies)
        return Mock(stage="complete", command=command, arm_published_ns=timing[0], action_timing=timing)

    robot.send_action.side_effect = submit
    for i, timing in enumerate(timings):
        row = SimpleNamespace(control_timestamp_ns=100 + i)
        loop.execute_control_step(row.control_timestamp_ns, row)
        saved, cmd, start, stamps = recorder.queue.get_nowait()
        assert saved is row and cmd is robot.send_action.call_args.args[0]
        assert stamps == timing and start == (i == 0)
        result.arm_qpos = None  # Next tick resubmits the previous complete target.
