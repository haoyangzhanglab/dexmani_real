import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from dexmani_real.config.real import RealConfig, load_config
from dexmani_real.control.actions import ActionMapper, ActionResult
from dexmani_real.control.ik import (
    TASK_SCALE,
    IKResult,
    IKSolver,
    jacobian_singularity_metrics,
)


class IKQualityTests(unittest.TestCase):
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
        assert result.diagnostics is not None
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
        assert result.diagnostics is not None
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

    def test_positive_optimizer_statuses_report_convergence(self):
        for status in (1, 2, 3, 4):
            with self.subTest(status=status):
                result = self.partial(self.q, status=status)
                np.testing.assert_equal(result.qpos, self.q)
                assert result.diagnostics is not None
                self.assertEqual(result.diagnostics.status, status)
                self.assertEqual(result.diagnostics.termination, "converged")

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
        assert result.diagnostics is not None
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
        assert diag is not None
        self.assertAlmostEqual(diag.min_singular_value, singular[-1], places=6)
        self.assertAlmostEqual(
            diag.condition_number, singular[0] / singular[-1], places=5
        )

    def test_singularity_diagnostics_do_not_change_the_command(self):
        self.pose.p[0] += 0.015
        anchor = self.q.copy()
        anchor[1] += 0.1
        nominal = self.solver.solve(self.pose, self.q, anchor, h=0.1)
        self.assertIsNotNone(nominal.qpos)
        assert nominal.diagnostics is not None
        self.assertGreater(nominal.diagnostics.min_singular_value, 0.0)
        with patch(
            "dexmani_real.control.ik.jacobian_singularity_metrics",
            return_value=(0.0, 1e12),
        ):
            rank_deficient = self.solver.solve(self.pose, self.q, anchor, h=0.1)
        assert rank_deficient.diagnostics is not None
        self.assertEqual(rank_deficient.diagnostics.min_singular_value, 0.0)
        self.assertEqual(rank_deficient.diagnostics.condition_number, 1e12)
        assert rank_deficient.qpos is not None and nominal.qpos is not None
        np.testing.assert_array_equal(rank_deficient.qpos, nominal.qpos)

    def test_configured_target_speed_reaches_eef_solver(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "experiment.py"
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

    def test_result_can_describe_a_rejection_without_an_optimizer_sample(self):
        result = IKResult(qpos=None, reason="test veto")
        self.assertIsNone(result.diagnostics)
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
        command = SimpleNamespace(arm_qpos=target.action.arm_qpos)
        vr.commit(command, target, arm_published_ns=200, submit_end_ns=210)
        assert vr.ik_reference is not None and vr.wrist is not None
        np.testing.assert_equal(vr.ik_reference.command, command.arm_qpos)
        self.assertEqual(vr.ik_reference.submitted_ns, 200)
        self.assertIs(vr.wrist.previous, target.action.eef_pose)

        row.vr["wrist_pos"][0] += 0.1
        with patch.object(
            mapper,
            "map_eef",
            return_value=ActionResult(None, None, "final_eef_workspace"),
        ):
            rejected = vr.compute_target(
                row, control_ns=300, on_secondary_interrupt=Mock()
            )
        self.assertEqual(vr.ik_reference.submitted_ns, 200)
        vr.commit(command, rejected, arm_published_ns=400, submit_end_ns=410)
        self.assertEqual(vr.ik_reference.submitted_ns, 400)
        np.testing.assert_equal(vr.ik_reference.command, command.arm_qpos)
        self.assertIs(vr.wrist.previous, target.action.eef_pose)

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
        assert result.diagnostics is not None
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
