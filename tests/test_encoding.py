"""Numerical checks for model selection and train-only preprocessing."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final_analysis"))
import common


class EncodingTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(402)

    def problem(self):
        z = self.rng.normal(size=(90, 229))
        y = self.rng.normal(size=(90, 4))
        return {
            "gram": z.T @ z, "rhs": z.T @ y,
            "ztest": self.rng.normal(size=(18, 229)),
            "ysd": np.array([1.0, 2.0, 0.5, 3.0]), "ymean": np.arange(4.0),
        }

    def test_block_solver_matches_full_cholesky(self):
        """Check all 392 candidate losses against representative direct solves."""
        p = self.problem()
        target = self.rng.normal(size=(18, 4))
        with threadpool_limits(limits=1):
            losses = common.validation_losses(p, target, check_solver=True)
        self.assertEqual(losses.shape, (392, 4))
        for index in [0, 7, 136, 391]:
            c, a, e = common.CANDIDATES[index]
            predicted = common.predict_prepared(p, common.direct_beta(p, c, a, e))
            np.testing.assert_allclose(losses[index], ((target - predicted) ** 2).sum(0))

    def test_exact_exclusion_is_control_only_fit(self):
        p = self.problem()
        beta = common.direct_beta(p, 10.0, 100.0, np.inf)
        self.assertTrue(np.all(beta[101:] == 0))
        penalties = np.r_[np.full(49, 10.0), np.full(52, 100.0)]
        expected = np.linalg.solve(
            p["gram"][:101, :101] + np.diag(penalties), p["rhs"][:101]
        )
        np.testing.assert_allclose(beta[:101], expected, atol=1e-12)

    def test_heldout_changes_do_not_fit_pca_scalers_or_targets(self):
        """Changing held-out text or BOLD must not change learned preprocessing."""
        e = self.rng.normal(size=(1040, 40))
        c = self.rng.normal(size=(1040, 49))
        y = self.rng.normal(size=(1040, 4))
        base = self.rng.normal(size=(1040, 52))
        train, test = np.arange(10, 140), np.arange(300, 325)
        with patch.object(common, "load_base", return_value=base):
            p1 = common.prepare(e, train, test, c, y)
            e2, c2, y2 = e.copy(), c.copy(), y.copy()
            e2[290:330] += 1000
            c2[test] -= 500
            y2[test] *= 10000
            p2 = common.prepare(e2, train, test, c2, y2)
        for name in ["gram", "rhs", "ymean", "ysd"]:
            np.testing.assert_allclose(p1[name], p2[name], atol=1e-12)
        np.testing.assert_allclose(p1["pca"].components_, p2["pca"].components_)
        self.assertFalse(np.allclose(p1["ztest"], p2["ztest"]))


if __name__ == "__main__":
    unittest.main()
