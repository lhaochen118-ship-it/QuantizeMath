"""Cheap API regressions for bounded-condition rotation. No model inference."""

import unittest

import numpy as np

from qcalib.bounded_rotation import (
    cap_action,
    excess_bounds,
    iw_factors,
    project_gram,
    projected_action,
    row_gap,
    rtn_excess,
    sharp_constant,
    worst_gap,
)
from qcalib.rotation_risk import factor


class TestBounded(unittest.TestCase):
    def test_singular_and_near_spherical(self):
        for parts in [(3,), (1, 2), (1, 1, 1)]:
            for K in [1.0, 1.0 + 1e-11, 1.01, 4.0, 64.0]:
                for n in [0, 1, 3, 4, 9, 100]:
                    X = np.random.default_rng(n).normal(size=(n, 3))
                    S = X.T @ X
                    B = projected_action(S, parts, K)
                    # n argument in factor is ignored by the uncorrected formula
                    # beyond its invertibility guard. Q is already regularized.
                    ref = (
                        factor(project_gram(S, K), 4, parts, False) if n else np.eye(3)
                    )
                    np.testing.assert_allclose(B, ref, atol=1e-11)
                    lo, hi = excess_bounds(n, parts, K)
                    self.assertTrue(0 <= lo <= hi)
                    if n == 0:
                        self.assertEqual(hi, rtn_excess(3, K))

    def test_scalar_limits(self):
        self.assertEqual(sharp_constant((8,), 1), 0)
        self.assertAlmostEqual(sharp_constant((8,), 1.001), 4.375)
        self.assertAlmostEqual(sharp_constant((1, 1), 3), 0.75)
        np.testing.assert_allclose(iw_factors(11, (1, 1, 1)), 7 / np.arange(7, 10))

    def test_row_certificate(self):
        x = np.array([[1.0, 0.0], [0.0, 1.0]])
        y = np.array([[0.0, 1.0], [1.0, 0.0]])
        gaps = row_gap(x, y, np.eye(2), 3)
        np.testing.assert_allclose(gaps, [2, 2])
        self.assertEqual(worst_gap(y.T @ y - x.T @ x, 3), 0.0)

    def test_reject_bad_inputs(self):
        for bad in (0.0, 0.9, np.inf, np.nan):
            with self.assertRaises(ValueError):
                cap_action(np.eye(2), (2,), bad)
        with self.assertRaises(ValueError):
            cap_action(np.array([[1.0, 1.0], [0.0, 1.0]]), (1, 1), 2)
        with self.assertRaises(ValueError):
            cap_action(np.diag([1.0, 2.0]), (2,), 2)
        with self.assertRaises(ValueError):
            iw_factors(3, (2,))


if __name__ == "__main__":
    unittest.main()
