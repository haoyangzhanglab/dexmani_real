import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from dexmani_real.config.real import RealConfig, load_config
from dexmani_real.control.actions import ActionMapper
from dexmani_real.control.ik import (
    TASK_SCALE,
    IKResult,
    IKSolver,
    classify_termination,
    jacobian_singularity_metrics,
    singularity_regularization_scale,
)


class IKQualityTests(unittest.TestCase):
    def test_termination_classification(self):
        self.assertEqual(classify_termination(None), "no_step")
        self.assertEqual(classify_termination(-1), "failed")
        self.assertEqual(classify_termination(0), "max_nfev")
        for status in (1, 2, 3, 4):
            self.assertEqual(classify_termination(status), "converged")

    def test_jacobian_metrics_for_well_conditioned_matrix(self):
        jacobian = np.zeros((6, 7), dtype=np.float64)
        jacobian[:, :6] = np.diag([1.0, 0.8, 0.6, 0.4, 0.2, 0.1])
        sigma_min, condition = jacobian_singularity_metrics(jacobian)
        self.assertAlmostEqual(sigma_min, 0.1)
        self.assertAlmostEqual(condition, 10.0)

    def test_jacobian_metrics_detect_rank_deficiency(self):
        jacobian = np.zeros((6, 7), dtype=np.float64)
        jacobian[:5, :5] = np.eye(5)
        sigma_min, condition = jacobian_singularity_metrics(jacobian)
        self.assertEqual(sigma_min, 0.0)
        self.assertGreaterEqual(condition, 1e12)
        self.assertTrue(np.isfinite(condition))

    def test_zero_jacobian_uses_finite_condition_sentinel(self):
        sigma_min, condition = jacobian_singularity_metrics(np.zeros((6, 7)))
        self.assertEqual(sigma_min, 0.0)
        self.assertEqual(condition, 1e12)
        self.assertTrue(np.isfinite(condition))

    def test_jacobian_metrics_reject_invalid_input(self):
        with self.assertRaises(ValueError):
            jacobian_singularity_metrics(np.zeros((5, 7)))
        with self.assertRaises(ValueError):
            jacobian_singularity_metrics(np.full((6, 7), np.nan))

    def test_regularization_is_unmodified_away_from_singularity(self):
        self.assertEqual(
            singularity_regularization_scale(0.08, threshold=0.05, max_scale=3.0),
            1.0,
        )
        self.assertEqual(
            singularity_regularization_scale(0.05, threshold=0.05, max_scale=3.0),
            1.0,
        )

    def test_regularization_increases_and_is_capped_near_singularity(self):
        self.assertEqual(
            singularity_regularization_scale(0.025, threshold=0.05, max_scale=3.0),
            3.0,
        )
        self.assertEqual(
            singularity_regularization_scale(0.0, threshold=0.05, max_scale=2.5),
            2.5,
        )

    def test_very_small_experimental_threshold_does_not_weaken_regularization(self):
        self.assertEqual(
            singularity_regularization_scale(0.0, threshold=1e-15, max_scale=2.0), 2.0
        )

    def test_regularization_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            singularity_regularization_scale(-0.1, threshold=0.05, max_scale=3.0)
        with self.assertRaises(ValueError):
            singularity_regularization_scale(0.1, threshold=0.0, max_scale=3.0)
        with self.assertRaises(ValueError):
            singularity_regularization_scale(0.1, threshold=0.05, max_scale=0.5)


class SolverTests(unittest.TestCase):
    def setUp(self):
        self.cfg = RealConfig()
        self.solver = IKSolver(self.cfg.arm, self.cfg.environment, target_speed=1.0)
        self.q = np.array(self.cfg.arm.home_qpos)
        self.pose = self.solver.compute_eef_pose_base(self.q)

    def partial(self, x, *, anchor=None, target=None, status=0, optimality=0.1):
        reply = SimpleNamespace(
            x=x, status=status, nfev=30, optimality=optimality, message="test status"
        )
        with patch("dexmani_real.control.ik.least_squares", return_value=reply):
            return self.solver.solve(
                target or self.pose,
                self.q,
                self.q if anchor is None else anchor,
                h=0.01,
            )

    def test_max_nfev_accepts_bounded_progress(self):
        new = self.q.copy()
        new[0] += 0.005
        result = self.partial(new, target=self.solver.compute_eef_pose_base(new))
        np.testing.assert_equal(result.qpos, new)
        self.assertEqual(result.diagnostics.termination, "max_nfev")
        self.assertGreater(
            result.diagnostics.initial_pose_error, result.diagnostics.final_pose_error
        )

    def test_max_nfev_rejects_actual_pose_regression_even_when_anchor_improves_cost(
        self,
    ):
        anchor, new = self.q.copy(), self.q.copy()
        anchor[0] += 1.0
        new[0] += 1e-4
        result = self.partial(new, anchor=anchor)
        self.assertIsNone(result.qpos)
        self.assertEqual(result.reason, "ik_pose_error_increased")
        self.assertGreater(
            result.diagnostics.final_pose_error, result.diagnostics.initial_pose_error
        )

    def test_bad_optimizer_results_propagate_fault(self):
        for q, status, optimality, error, match in (
            (np.full(7, np.nan), 0, 0.1, ValueError, "finite"),
            (self.q, -1, 0.1, RuntimeError, "optimizer failed"),
            (self.q, 0, np.nan, RuntimeError, "optimality"),
            (self.q + 0.0002, 0, 0.1, RuntimeError, "objective increased"),
        ):
            with self.subTest(match=match), self.assertRaisesRegex(error, match):
                self.partial(q, status=status, optimality=optimality)

    def test_partial_solution_cannot_exceed_speed_or_hard_limit(self):
        new = self.q.copy()
        new[6] += 0.010001
        with self.assertRaisesRegex(ValueError, "limits"):
            self.partial(new)
        self.q[6] = self.cfg.arm.joint_limit_upper[6] - 0.0001
        new = self.q.copy()
        new[6] += 0.0002
        with self.assertRaisesRegex(ValueError, "limits"):
            self.partial(new)

    def test_no_step_and_workspace_rejection(self):
        with patch("dexmani_real.control.ik.least_squares", side_effect=AssertionError):
            result = self.solver.solve(self.pose, self.q, self.q, h=0.0)
        np.testing.assert_equal(result.qpos, self.q)
        self.assertEqual(
            (result.diagnostics.termination, result.diagnostics.nfev), ("no_step", 0)
        )
        self.q[1] += 0.4
        result = self.partial(self.q, target=self.solver.compute_eef_pose_base(self.q))
        self.assertEqual(result.reason, "final_eef_workspace")
        self.assertIsNone(result.qpos)

    def test_measured_local_spectrum_matches_cartesian_finite_differences(self):
        fk = self.solver.fk
        origin = fk.pin.SE3(fk.forward(self.q))
        # Pinocchio motion convention is independently assembled from LOCAL translation and SO(3).
        columns = []
        for axis in np.eye(7):
            delta = origin.actInv(fk.pin.SE3(fk.forward(self.q + 1e-7 * axis)))
            columns.append(np.r_[delta.translation, fk.pin.log3(delta.rotation)] / 1e-7)
        singular = np.linalg.svd(
            TASK_SCALE[:, None] * np.array(columns).T, compute_uv=False
        )
        diag = self.solver.solve(self.pose, self.q, self.q, h=0.0).diagnostics
        self.assertAlmostEqual(diag.min_singular_value, singular[-1], places=6)
        self.assertAlmostEqual(
            diag.condition_number, singular[0] / singular[-1], places=5
        )

    def test_scale_changes_the_solved_objective_with_identical_bounds(self):
        self.pose.p[0] += 0.015
        values = []
        for cap in (1.0, 5.0):
            solver = IKSolver(
                self.cfg.arm,
                self.cfg.environment,
                target_speed=1.0,
                singularity_sigma_threshold=10.0,
                singularity_max_regularization_scale=cap,
            )
            result = solver.solve(self.pose, self.q, self.q, h=0.1)
            self.assertEqual(result.diagnostics.regularization_scale, cap)
            self.assertLessEqual(np.max(np.abs(result.qpos - self.q)), 0.1)
            values.append(result.qpos)
        self.assertLess(
            np.linalg.norm(values[1] - self.q), np.linalg.norm(values[0] - self.q)
        )

    def test_old_config_loads_and_maps_eef(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "legacy.py")
            path.write_text(
                "from dexmani_real.config.real import RealConfig, MotionConfig\n"
                "CONFIG = RealConfig(motion=MotionConfig(ik_target_speed_deg_s=62))\n"
            )
            cfg = load_config(path)
        mapper = ActionMapper.for_mode(
            "eef",
            arm=cfg.arm,
            hand=replace(cfg.hand, enabled=False),
            motion=cfg.motion,
            environment=cfg.environment,
        )
        result = mapper.map_eef(self.pose, None, (self.q, self.q, self.q, 0.03))
        self.assertAlmostEqual(mapper.solver.speed, np.deg2rad(62))
        self.assertEqual(result.ik_diagnostics.termination, "converged")
        self.assertIsNone(IKResult(qpos=self.q).diagnostics)

    def test_vr_timing_and_only_committed_commands_advance_reference(self):
        from dexmani_real.teleop.vr import VRController

        mapper = ActionMapper.for_mode(
            "eef",
            arm=self.cfg.arm,
            hand=replace(self.cfg.hand, enabled=False),
            motion=self.cfg.motion,
            environment=self.cfg.environment,
        )
        timing = Mock()
        vr = VRController(mapper, None, self.cfg.teleop, np.eye(3), timing=timing)
        row = SimpleNamespace(
            arm={"qpos": [self.q]},
            vr={"wrist_pos": np.zeros(3), "wrist_quat_wxyz": np.array([1.0, 0, 0, 0])},
            control_timestamp_ns=100,
        )
        vr.reset(row)
        row.vr["wrist_pos"][0] = 0.1
        target = vr.compute_target(row, control_ns=100, on_secondary_interrupt=Mock())
        self.assertEqual(
            timing.add.call_args.kwargs["ik_diagnostics"]["termination"], "converged"
        )
        self.assertIsNone(vr.ik_reference)
        # The submitted command may differ from a proposal (e.g. resubmitting a held target).
        vr.commit(
            SimpleNamespace(arm_qpos=self.q),
            target,
            arm_published_ns=200,
            submit_end_ns=210,
        )
        np.testing.assert_equal(vr.ik_reference.command, self.q)
        self.assertEqual(vr.ik_reference.submitted_ns, 200)

    def test_keyboard_timing_survives_downstream_rejection(self):
        from dexmani_real.teleop.keyboard import CartesianJog

        timing = Mock()
        jog = CartesianJog(
            self.solver,
            self.cfg.keyboard_teleop,
            self.solver.workspace.T,
            timing=timing,
        )
        jog.target_rejection = lambda _: "test veto"
        result, _ = jog.propose({"w"}, self.q, control_ns=100)
        self.assertEqual(result.reason, "test veto")
        self.assertIsNone(result.qpos)
        self.assertIsNone(jog.ik_reference)
        self.assertEqual(
            timing.add.call_args.kwargs["ik_diagnostics"]["status"],
            result.diagnostics.status,
        )

    def test_failed_keyboard_submission_never_advances_reference(self):
        from threading import Lock

        from dexmani_real.teleop.keyboard import CartesianJog

        jog = CartesianJog(
            self.solver, self.cfg.keyboard_teleop, self.solver.workspace.T
        )
        robot = Mock()
        robot.motion.lock = Lock()
        robot.motion.stop_signal.is_set.return_value = False
        robot.read_state.return_value = SimpleNamespace(arm={"qpos": [self.q]})
        robot.send_action.side_effect = RuntimeError("mock submit failed")
        keys = Mock()
        keys.snapshot.return_value = {"w"}
        with (
            patch(
                "dexmani_real.teleop.keyboard.check_device_feedback", return_value=[]
            ),
            self.assertRaisesRegex(RuntimeError, "mock submit failed"),
        ):
            jog.step(robot, keys, self.cfg)
        self.assertIsNone(jog.ik_reference)


if __name__ == "__main__":
    unittest.main()
