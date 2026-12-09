import unittest

import pytest

from dexmani_real.config.real import RealConfig
from dexmani_real.runtime.timing_analysis import summarize_control
from dexmani_real.runtime.trace import TeleopTiming


class HandTimingTests(unittest.TestCase):
    def test_latencies_and_outcomes_are_reported_per_event(self):
        def sample(ms, succeeded, **fields):
            return {"timestamp_ns": 10, "finished_ns": 10 + ms * 1_000_000, "succeeded": succeeded, **fields}

        reads = [sample(10, True), sample(30, False), sample(20, True)]
        writes = [sample(2, False, event="hand_send"), sample(6, False, event="hand_send")]
        summary = summarize_control(writes, reads)
        for event, total, successes, failures, p50, p95, p99, maximum in (
            ("hand_feedback", 3, 2, 1, 20, 29, 29.8, 30),
            ("hand_send", 2, 0, 2, 4, 5.8, 5.96, 6),
        ):
            with self.subTest(event=event):
                stats = summary[event]
                self.assertEqual(stats["samples"], total)
                self.assertEqual(stats["successful_samples"], successes)
                self.assertEqual(stats["failed_samples"], failures)
                self.assertAlmostEqual(stats["p50_ms"], p50)
                self.assertAlmostEqual(stats["p95_ms"], p95)
                self.assertAlmostEqual(stats["p99_ms"], p99)
                self.assertEqual(stats["max_ms"], maximum)

    def test_empty_events_have_zero_counts_and_no_latencies(self):
        counts = {"read_errors": 2}
        summary = summarize_control([
            {"event": "control_miss", "slots": 3}, {"event": "control_skip"},
            {"event": "hand_retarget", "timestamp_ns": 0, "finished_ns": 2_500_000, "succeeded": False},
            {"event": "xhand_crc", "counts": counts},
        ], [])
        for event in ("hand_feedback", "hand_send"):
            with self.subTest(event=event):
                self.assertEqual(summary[event], {
                    "samples": 0, "successful_samples": 0, "failed_samples": 0,
                    "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None,
                })
        self.assertEqual(summary["control_missed_slots"], 3)
        self.assertEqual(summary["control_skipped_ticks"], 1)
        self.assertEqual(summary["xhand_session_crc_counts"], counts)
        self.assertEqual(summary["hand_retarget"], {
            "duration_ms": {"samples": 1, "p50": 2.5, "p95": 2.5, "p99": 2.5, "max": 2.5},
            "failed_samples": 1,
        })


def test_summary_joins_servo_calls_to_partial_publications_and_excludes_idle_periods():
    from dexmani_real.runtime.timing_analysis import summarize_timing

    def samples(*rows):
        return {"samples": rows, "dropped": 0}

    trace = {
        "metadata": {"servo_hz": 100, "mode": "jog"},
        "control": samples(
            {"event": "control_tick", "timestamp_ns": 1_000_000},
            {"event": "command_submit", "timestamp_ns": 2_000_000, "arm_published_ns": 3_000_000,
             "finished_ns": 7_000_000, "accepted": False},
            {"event": "control_tick", "timestamp_ns": 21_000_000},
            {"event": "jog_ready", "timestamp_ns": 100_000_000},
            {"event": "control_tick", "timestamp_ns": 120_000_000},
        ),
        "servo": samples({"scheduled_ns": 5_000_000, "sdk_started_ns": 5_000_000, "sdk_finished_ns": 6_000_000,
                          "goal_published_ns": 3_000_000, "succeeded": True}),
        "feedback": samples(),
        "hand_feedback": samples(),
    }
    dispatch = summarize_timing(trace)["dispatch"]
    assert dispatch["control_period_ms"]["max"] == 20
    assert dispatch["command_submit_ms"]["max"] == 5
    assert dispatch["publish_to_first_servo_ms"]["max"] == 2


def test_timing_output_preserves_a_file_created_after_recording_started(tmp_path):
    config = RealConfig()
    path = tmp_path / "timing.json"
    timing = TeleopTiming(path, mode="jog", control_hz=30, arm=config.arm, motion=config.motion)
    path.write_text("other recording", encoding="utf-8")
    with pytest.raises(FileExistsError):
        timing.write()
    assert path.read_text(encoding="utf-8") == "other recording"
    assert list(tmp_path.iterdir()) == [path]


def test_timing_serialization_failure_leaves_no_partial_output(tmp_path):
    config = RealConfig()
    timing = TeleopTiming(tmp_path / "timing.json", mode="replay", control_hz=20, arm=config.arm, motion=config.motion)
    timing.add("sample", qpos=[float("nan")])
    with pytest.raises(ValueError, match="JSON"):
        timing.write()
    assert not list(tmp_path.iterdir())
