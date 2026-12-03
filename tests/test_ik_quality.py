import unittest

import numpy as np

from dexmani_real.control.ik import (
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
            singularity_regularization_scale(
                0.08, threshold=0.05, max_scale=3.0
            ),
            1.0,
        )
        self.assertEqual(
            singularity_regularization_scale(
                0.05, threshold=0.05, max_scale=3.0
            ),
            1.0,
        )

    def test_regularization_increases_and_is_capped_near_singularity(self):
        self.assertEqual(
            singularity_regularization_scale(
                0.025, threshold=0.05, max_scale=3.0
            ),
            3.0,
        )
        self.assertEqual(
            singularity_regularization_scale(
                0.0, threshold=0.05, max_scale=2.5
            ),
            2.5,
        )

    def test_regularization_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            singularity_regularization_scale(
                -0.1, threshold=0.05, max_scale=3.0
            )
        with self.assertRaises(ValueError):
            singularity_regularization_scale(
                0.1, threshold=0.0, max_scale=3.0
            )
        with self.assertRaises(ValueError):
            singularity_regularization_scale(
                0.1, threshold=0.05, max_scale=0.5
            )


if __name__ == "__main__":
    unittest.main()
