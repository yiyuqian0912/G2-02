import unittest

import numpy as np

from rind_phase2.rds import effective_layers, rds_decomposition, same_layers


def run(response, obstacle=None, **options):
    response = np.asarray(response, dtype=np.float64)
    return rds_decomposition(response, np.zeros(response.shape, bool) if obstacle is None else obstacle, **options)


def layers(result):
    return sorted((round(float(a), 9), mask.astype(int).tolist())
                  for a, mask in zip(result["intensities"], result["masks"]))


class RDSTests(unittest.TestCase):
    def test_disconnected_support_is_one_layer(self):
        self.assertEqual(layers(run([.5, 0, .5])), [(.5, [1, 0, 1])])

    def test_rise_seeds_recover_a_part_covered_by_a_stronger_layer(self):
        # Layer .5 is on {1, 4}. Voxel 4 also carries .8 and never shows level .5.
        truth = np.array([[0, 1, 0, 0, 1, 0], [0, 0, 0, 1, 1, 1]], bool)
        result = run(.5 * truth[0] + .8 * truth[1])
        self.assertEqual(layers(result), [(.5, [0, 1, 0, 0, 1, 0]), (.8, [0, 0, 0, 1, 1, 1])])
        np.testing.assert_allclose(result["boundary_scores"], 1)

    def test_other_layer_exit_does_not_stop_propagation(self):
        self.assertEqual(layers(run([0, .3, .8, .3, 0])), [(.3, [0, 1, 1, 1, 0]), (.5, [0, 0, 1, 0, 0])])

    def test_exchange_across_one_voxel_pair_is_not_identifiable(self):
        # Appendix A: (0, .4, .7) has two decompositions. RDS returns one that reconstructs.
        result = run([0, .4, .7])
        self.assertEqual(result["status"], "complete")
        np.testing.assert_allclose(result["intensities"] @ result["masks"], [0, .4, .7], atol=1e-9)

    def test_ties_choose_the_smallest_strength(self):
        result = run([0, .6, 0, .2, 0])
        np.testing.assert_allclose(result["intensities"], [.2, .6])

    def test_obstacles_separate_voxels_and_carry_no_layer(self):
        obstacle = np.array([0, 0, 1, 0, 0], bool)
        result = run([0, .4, 0, .9, 0], obstacle)
        self.assertEqual(layers(result), [(.4, [0, 1, 0, 0, 0]), (.9, [0, 0, 0, 1, 0])])
        self.assertFalse(result["masks"][:, obstacle].any())

    def test_skips_and_constant_response(self):
        self.assertEqual(run(np.zeros((3, 3)))["reason"], "all_dark")
        self.assertEqual(run(np.zeros((3, 3)), np.ones((3, 3), bool))["reason"], "no_free_voxels")
        result = run(np.full((3, 3), .7))
        self.assertEqual(len(result["masks"]), 1)
        self.assertTrue(result["masks"].all())

    def test_capacity_and_invalid_inputs(self):
        self.assertEqual(run([0, .3, 0, .5, 0], max_layers=1)["reason"], "layer_capacity_exceeded")
        for response, obstacle in (([np.nan], [False]), ([-1.], [False]), ([1.], [True])):
            with self.assertRaises(ValueError):
                run(response, np.array(obstacle))
        with self.assertRaises(ValueError):
            run([1.], tolerance=0)

    def test_truncation_stays_within_the_tolerance(self):
        rng = np.random.default_rng(3)
        for _ in range(200):
            y = np.round(rng.random((5, 5)) * 3) * .2 + rng.normal(size=(5, 5)) * 4e-4
            y = np.where(y < 1e-3, 0, y)
            result = run(y, tolerance=1e-3, max_layers=64)
            if result["status"] == "complete":
                self.assertLessEqual(result["reconstruction_max_error"], 1e-3 * (1 + 1e-6))

    def test_axis_permutations_flips_and_scale_do_not_change_the_layers(self):
        rng = np.random.default_rng(5)
        masks = rng.random((3, 4, 5, 6)) < .5
        y = np.tensordot([.31, .47, .83], masks, 1)
        base = run(y)
        for axes in ((2, 1, 0), (1, 0, 2)):
            other = run(y.transpose(axes))
            self.assertTrue(same_layers(list(base["masks"].transpose(0, *(a + 1 for a in axes))), list(other["masks"])))
        self.assertTrue(same_layers(list(base["masks"][:, ::-1]), list(run(y[::-1])["masks"])))
        self.assertTrue(same_layers(list(base["masks"]), list(run(y * .5, tolerance=5e-10)["masks"])))

    def test_sufficient_conditions_give_the_effective_layers(self):
        """Random windows that satisfy (A1)-(A3) of Appendix A, in one to three dimensions."""
        rng = np.random.default_rng(7)
        checked = 0
        for shape in ((24,), (9, 9), (5, 5, 5)):
            for _ in range(1200):
                obstacle = rng.random(shape) < .1
                free = ~obstacle
                masks = []
                for _ in range(int(rng.integers(1, 4))):
                    mask = np.zeros(shape, bool)
                    for _ in range(int(rng.integers(1, 3))):
                        low = [int(rng.integers(0, n)) for n in shape]
                        mask[tuple(slice(a, a + int(rng.integers(1, n))) for a, n in zip(low, shape))] = True
                    masks.append(mask & free)
                masks = effective_layers(masks, obstacle)
                if not masks:
                    continue
                stack = np.stack(masks)
                if not _single_change(stack, free) or not _seeded(stack, free):
                    continue
                strengths = rng.uniform(.05, 1, len(masks))
                result = rds_decomposition(np.tensordot(strengths, stack, 1), obstacle)
                self.assertEqual(result["status"], "complete")
                self.assertTrue(same_layers(list(result["masks"]), masks))
                np.testing.assert_allclose(np.sort(result["intensities"]), np.sort(strengths), atol=1e-12)
                checked += 1
        self.assertGreater(checked, 300)


def _pairs(array, axis):
    n = array.shape[axis]
    return array.take(range(n - 1), axis), array.take(range(1, n), axis)


def _single_change(stack, free):
    for axis in range(free.ndim):
        a, b = _pairs(stack, axis + 1)
        both = np.logical_and(*_pairs(free, axis))
        if np.any(((a != b).sum(0) > 1) & both):
            return False
    return True


def _seeded(stack, free):
    """(A2): every component touches its boundary, or has a voxel that no other layer covers."""
    for index, mask in enumerate(stack):
        outside = free & ~mask
        alone = mask & ~np.delete(stack, index, 0).any(0)
        good = alone.copy()
        for axis in range(mask.ndim):
            for step in (1, -1):
                moved = np.roll(outside, step, axis)
                edge = [slice(None)] * mask.ndim
                edge[axis] = 0 if step == 1 else -1
                moved[tuple(edge)] = False
                good |= mask & moved
        remaining = mask.copy()
        while remaining.any():
            component = np.zeros_like(mask)
            component[tuple(np.argwhere(remaining)[0])] = True
            while True:
                grown = component.copy()
                for axis in range(mask.ndim):
                    for step in (1, -1):
                        moved = np.roll(component, step, axis)
                        edge = [slice(None)] * mask.ndim
                        edge[axis] = 0 if step == 1 else -1
                        moved[tuple(edge)] = False
                        grown |= moved & mask
                if np.array_equal(grown, component):
                    break
                component = grown
            if not (component & good).any():
                return False
            remaining &= ~component
    return True


if __name__ == "__main__":
    unittest.main()
