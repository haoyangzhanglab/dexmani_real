import unittest
from queue import Queue
from unittest.mock import sentinel

import numpy as np

from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.robot.commands import RobotCommand


class RecorderSegmentTests(unittest.TestCase):
    def setUp(self):
        self.recorder = EpisodeRecorder(".", control_hz=20, hand=None)
        self.command = RobotCommand(np.zeros(7), np.ones(12))

    def test_first_row_and_first_row_after_gap_wait_for_a_command(self):
        recorder = self.recorder
        for first_row in (sentinel.episode_start, sentinel.after_gap):
            self.assertIsNone(recorder.append(sentinel.waiting))
            self.assertTrue(recorder.pending_segment_start)
            self.assertTrue(recorder.queue.empty())
            self.assertIsNone(recorder.append(first_row, self.command))
            self.assertEqual(recorder.queue.get_nowait(), (first_row, self.command, True))
            self.assertFalse(recorder.pending_segment_start)
            self.assertIsNone(recorder.append(sentinel.inside_segment))
            self.assertEqual(recorder.queue.get_nowait(), (sentinel.inside_segment, None, False))
            recorder.mark_gap()

    def test_queue_full_truncates_and_preserves_pending_start(self):
        recorder = self.recorder
        recorder.queue = Queue(maxsize=1)
        recorder.append(sentinel.first, self.command)
        recorder.mark_gap()
        self.assertEqual(recorder.append(sentinel.second, self.command), "recording_queue_full")
        self.assertEqual(recorder.recording_truncated_reason, "recording_queue_full")
        self.assertTrue(recorder.pending_segment_start)
        self.assertEqual(recorder.queue.get_nowait(), (sentinel.first, self.command, True))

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
