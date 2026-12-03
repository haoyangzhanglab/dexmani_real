import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from dexmani_real.config.real import RealConfig
from dexmani_real.data.raw import (
    ARM_ACTION_SEMANTICS,
    TIMING_ROW_DTYPE,
    robot_recording_parameters,
)
from dexmani_real.robot.model import XARM7_JOINT_NAMES, XHAND_SDK_JOINT_NAMES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/benchmark"))
from ik_inputs import raw_segments, settings, synthetic_segments
from ik_metrics import metrics, summarize
from ik_worker import derivatives, solver_for


class BenchmarkTests(unittest.TestCase):
    def test_derivatives_use_actual_intervals_and_midpoints(self):
        dt = np.array([0, 1, 3, 6, 10])
        trajectory = np.tile((dt**2)[:, None], (1, 7))
        step, vel, acc, jerk = derivatives(trajectory[0], trajectory, dt * 10**9)
        np.testing.assert_equal(step, [0, 1, 8, 27, 64])
        np.testing.assert_allclose(vel[1:], [1, 4, 9, 16])
        np.testing.assert_allclose(acc[2:], 2)
        np.testing.assert_allclose(jerk[3:], 0)

    def test_zero_duration_and_singleton_do_not_invent_derivatives(self):
        q = np.zeros(7)
        for clocks in (np.array([3]), np.array([3, 3])):
            result = derivatives(q, np.tile(q, (len(clocks), 1)), clocks)
            for derivative in result[1:]:
                self.assertTrue(np.isnan(derivative).all())
                self.assertEqual(len(derivative), len(clocks))

    def test_input_coverage_and_equivalent_elbow_targets(self):
        tracks = list(synthetic_segments())
        self.assertEqual(len({meta["scenario"] for meta, _ in tracks}), 6)
        elbow = [data for meta, data in tracks if meta["scenario"] == "Redundancy"]
        solver = solver_for(
            settings(robot_recording_parameters(RealConfig(), action_mode="eef"))
        )
        self.assertGreater(abs(elbow[1]["q0"][2] - elbow[0]["q0"][2]), 0.7)
        np.testing.assert_allclose(
            solver.fk.forward(elbow[0]["q0"]),
            solver.fk.forward(elbow[1]["q0"]),
            atol=1e-7,
        )
        np.testing.assert_equal(elbow[0]["targets"], elbow[1]["targets"])
        near = next(data for meta, data in tracks if meta["segment"] == "enter-exit")
        self.assertLess(np.linalg.norm(near["targets"][0] - near["targets"][-1]), 1e-8)
        self.assertGreater(
            np.linalg.norm(near["targets"][60] - near["targets"][-1]), 0.02
        )

    def test_optimizer_denominator_excludes_no_step(self):
        blocks = pd.DataFrame(
            {
                key: [1.0, 1.0, 1.0]
                for key in (
                    "pos_mm",
                    "rot_deg",
                    "step_rad",
                    "vel_rad_s",
                    "acc_rad_s2",
                    "jerk_rad_s3",
                    "sigma",
                    "condition",
                    "latency_ms",
                    "projected_mm",
                )
            }
        )
        blocks["accepted"] = [1, 0, 1]
        blocks["status"] = [1, 0, np.nan]
        values = metrics(blocks, blocks.latency_ms)
        self.assertEqual(values["attempts"], 2)
        self.assertEqual(values["converged_pct"], 50.0)
        self.assertEqual(values["max_nfev_pct"], 50.0)
        self.assertAlmostEqual(values["accepted_pct"], 200 / 3)

        blocks["source"] = "Raw"
        blocks["scenario"] = ["All", "NA", "NA"]
        blocks["latency_ms"] = [2.0, 3.0, 5.0]
        groups = {row["scenario"]: row for row in summarize(blocks, blocks)}
        self.assertEqual(groups[None]["frames"], 3)
        self.assertEqual(groups["All"]["latency_p50_ms"], 2.0)
        self.assertEqual(groups["NA"]["latency_p50_ms"], 4.0)

    def test_raw_resets_on_recorded_segments_and_preserves_source_clocks(self):
        cfg = RealConfig()
        q = np.array(cfg.arm.home_qpos)
        qs = np.tile(q, (6, 1))
        qs[4:, 0] = 0.3
        recorded = robot_recording_parameters(cfg, action_mode="eef")
        recorded.update(
            teleop=asdict(cfg.teleop), vr_to_robot_rotation=np.eye(3).tolist()
        )
        params = settings(recorded)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "episode_unit"
            path.mkdir()
            with h5py.File(path / "data.h5", "w") as data:
                data.create_group("meta").attrs.update(
                    termination_reason="operator",
                    control_hz=16.0,
                    collection_source="teleop",
                    task_label="test",
                    effective_parameters=json.dumps(recorded),
                    arm_action_semantics=ARM_ACTION_SEMANTICS,
                    arm_joint_names=json.dumps(XARM7_JOINT_NAMES),
                    hand_joint_names=json.dumps(XHAND_SDK_JOINT_NAMES),
                    joint_units="rad",
                )
                clock = np.array([100, 122, 160, 190, 250, 301])
                timing = np.zeros(len(clock), dtype=TIMING_ROW_DTYPE)
                timing["control_ns"], timing["arm_ns"], timing["observation_ns"] = (
                    clock,
                    clock - 1,
                    clock + 1,
                )
                data["timing/rows"], data["timing/segment_starts"] = timing, [0, 4]
                data["arm_qpos"], data["action_arm_joint_target"] = qs, qs
                hands = np.zeros((6, len(XHAND_SDK_JOINT_NAMES)))
                hands[1:, 0] = 0.1
                data["action_hand_joint_target"] = hands
                data["vr_wrist_pos"] = [
                    [0.0, 0, 0],
                    [0.01, 0, 0],
                    [0.02, 0, 0],
                    [0.03, 0, 0],
                    [0.1, 1.0, 0],
                    [0.2, 1.0, 0],
                ]
                data["vr_wrist_quat_wxyz"] = np.tile([1.0, 0, 0, 0], (6, 1))
                data["vr_wrist_recv_ts_ns"] = (clock - 2).astype(np.uint64)
            segments = list(raw_segments(path))
            with h5py.File(path / "data.h5", "r+") as data:
                data["meta"].attrs["collection_source"] = "dagger_intervention"
            expert = list(raw_segments(path))
        self.assertEqual(len(segments), 2)
        solver = solver_for(params)
        for (meta, seg), (start, end) in zip(segments, ((0, 4), (4, 6)), strict=True):
            self.assertEqual(meta["rows"], [start, end])
            np.testing.assert_equal(seg["clock_ns"], clock[start:end])
            np.testing.assert_equal(seg["arm_ns"], clock[start:end] - 1)
            np.testing.assert_equal(seg["wrist_ns"], clock[start:end] - 2)
            np.testing.assert_allclose(
                seg["targets"][0][:3], solver.fk.forward(qs[start])[:3, 3]
            )

        alpha, scale = cfg.teleop.ema_alpha_pos, cfg.teleop.vr_pos_scale
        first_x = segments[0][1]["targets"][0][0]
        x1 = alpha * 0.01 * scale
        x2 = (1 - alpha) * x1 + alpha * 0.02 * scale
        for (meta, segment), held, prev in ((segments[0], 2, x1), (expert[0], 0, x2)):
            self.assertEqual(meta["inferred_hold_frames"], held)
            # The hand-only update at row 1 advanced EMA. Row 2 only advanced it in DAgger.
            self.assertAlmostEqual(segment["targets"][2][0] - first_x, x2)
            self.assertAlmostEqual(
                segment["targets"][3][0] - first_x,
                (1 - alpha) * prev + alpha * 0.03 * scale,
            )


if __name__ == "__main__":
    unittest.main()
