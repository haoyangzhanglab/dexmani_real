import unittest

from dexmani_real.runtime.teleop_timing import summarize_control


class HandTimingTests(unittest.TestCase):
    def test_latencies_and_outcomes_are_reported_per_event(self):
        samples = []
        for event, duration_ms, succeeded in (
            ("hand_feedback", 10, True), ("hand_send", 2, False),
            ("hand_feedback", 30, False), ("hand_send", 6, False), ("hand_feedback", 20, True),
        ):
            start_ns = (len(samples) + 1) * 1_000_000_000
            samples.append({
                "event": event, "timestamp_ns": start_ns, "finished_ns": start_ns + duration_ms * 1_000_000,
                "succeeded": succeeded,
            })
        summary = summarize_control(samples)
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
        ])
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
