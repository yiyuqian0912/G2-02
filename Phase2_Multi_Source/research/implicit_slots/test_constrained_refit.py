import unittest

import numpy as np
import torch

from constrained_refit import constrained_strengths, nonnegative_least_squares
from sequential_count_shape import conserved_strengths


def call(function, masks, y, tolerance=1e-6):
    masks, y = torch.as_tensor(masks)[None], torch.as_tensor(np.asarray(y, dtype=np.float32))[None]
    active = torch.ones(1, masks.shape[1], dtype=torch.bool)
    fit, residual, accepted = function(masks, active, y, torch.tensor([tolerance], dtype=torch.float64),
                                       torch.ones(1, masks.shape[1], dtype=torch.float64) * .1)
    return fit[0].numpy(), residual[0].numpy(), bool(accepted[0])


class ConstrainedRefitTests(unittest.TestCase):
    def test_exact_decompositions_are_recovered_and_accepted(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            masks = rng.random((int(rng.integers(1, 6)), 6, 6)) < .5
            masks = masks[masks.any((1, 2))]
            if np.linalg.matrix_rank(masks.reshape(len(masks), -1).astype(float)) < len(masks):
                continue
            a = rng.uniform(.05, 1, len(masks)).astype(np.float32)
            fit, residual, accepted = call(constrained_strengths, masks, np.tensordot(a, masks, 1))
            self.assertTrue(accepted)
            self.assertGreaterEqual(residual.min(), 0)
            np.testing.assert_allclose(fit, a, atol=2e-6)

    def test_result_is_feasible_and_no_feasible_point_is_better(self):
        rng = np.random.default_rng(2)
        improved = 0
        for _ in range(120):
            masks = rng.random((3, 5, 5)) < .5
            if not masks.any((1, 2)).all():
                continue
            y = rng.random((5, 5)).astype(np.float32)
            fit, residual, _ = call(constrained_strengths, masks, y)
            self.assertGreaterEqual(fit.min(), 0)
            self.assertGreaterEqual(residual.min(), 0)
            best = float((residual ** 2).sum())
            flat, target = masks.reshape(3, -1), y.astype(np.float64).ravel()
            for _ in range(300):
                # Random directions from the solution, shrunk until feasible.
                trial = np.maximum(fit + rng.normal(size=3) * rng.choice([1e-3, 1e-2, .1, .5]), 0)
                total = trial @ flat
                ratio = np.min(np.where(total > 0, target / np.maximum(total, 1e-300), 1))
                trial = trial * min(1, ratio)
                self.assertGreaterEqual(float(((target - trial @ flat) ** 2).sum()), best - 1e-9)
            _, old, _ = call(conserved_strengths, masks, y)
            self.assertLessEqual(best, float((old ** 2).sum()) + 1e-9)
            improved += best < float((old ** 2).sum()) - 1e-6
        self.assertGreater(improved, 20)

    def test_dependent_masks_accept_a_positive_solution(self):
        left = np.zeros((4, 4), bool)
        left[:, :2] = True
        masks = np.stack([left, ~left, np.ones((4, 4), bool)])
        y = .3 * masks[0] + .2 * masks[1] + .4 * masks[2]
        fit, residual, accepted = call(constrained_strengths, masks, y)
        np.testing.assert_allclose(np.tensordot(fit, masks, 1), y, atol=1e-6)
        self.assertGreaterEqual(residual.min(), 0)
        self.assertEqual(accepted, bool((fit > 0).all()))

    def test_rejections(self):
        full, empty = np.ones((3, 3), bool), np.zeros((3, 3), bool)
        self.assertFalse(call(constrained_strengths, np.stack([full, empty]), np.full((3, 3), .5))[2])      # empty mask
        self.assertFalse(call(constrained_strengths, np.stack([full]), np.zeros((3, 3)))[2])                # zero strength
        y = np.full((3, 3), .5)
        y[0, 0] = .9
        fit, residual, accepted = call(constrained_strengths, np.stack([full]), y)                         # unexplained
        self.assertFalse(accepted)
        self.assertAlmostEqual(float(fit[0]), .5, places=6)
        self.assertGreaterEqual(residual.min(), 0)

    def test_inactive_slots_and_batches(self):
        masks = torch.ones(2, 2, 3, 3, dtype=torch.bool)
        active = torch.tensor([[True, False], [False, False]])
        y = torch.full((2, 3, 3), .5)
        fit, residual, accepted = constrained_strengths(masks, active, y, torch.full((2,), 1e-6, dtype=torch.float64))
        np.testing.assert_allclose(fit.numpy(), [[.5, 0], [0, 0]], atol=1e-7)
        self.assertEqual(accepted.tolist(), [True, False])

    def test_nnls_optimality(self):
        rng = np.random.default_rng(3)
        for _ in range(100):
            matrix, target = rng.normal(size=(8, 5)), rng.normal(size=8)
            x = nonnegative_least_squares(matrix, target)
            gradient = matrix.T @ (target - matrix @ x)
            self.assertGreaterEqual(x.min(), 0)
            self.assertLessEqual(gradient.max(), 1e-10)
            np.testing.assert_allclose(gradient[x > 0], 0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
