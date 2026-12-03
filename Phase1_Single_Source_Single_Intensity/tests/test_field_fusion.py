import itertools
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from rind_phase1.active_rl.core import Window
from rind_phase1.active_rl.experiment import (action_cost, episode_return, localization_score, quality_reward,
                                              reward_description)
from rind_phase1.active_rl.field_fusion import (HypothesisTracks, PeakMinimum, consistency, inside_box, relative_log,
                                                summary_map)
from rind_phase1.active_rl.frontier import make_env, make_policy
from rind_phase1.active_rl.locator import Belief, FusionConflictError, policy_inputs


def log(*values):
    return torch.tensor(values, dtype=torch.float64).log()


def fixture(method='peak_minimum', threshold=.2):
    axis = (torch.arange(8) + .5) * 16
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    loc = SimpleNamespace(grid=8, world=128, tile=16, spacing=16, device=torch.device('cpu'),
                          xy=torch.stack((xx, yy), -1).reshape(-1, 2), prior=torch.full((64,), -np.log(64)))
    return loc, Belief(loc, method=method, consistency_threshold=threshold)


class FusionTests(unittest.TestCase):
    def test_broad_field_does_not_flatten_a_sharp_one(self):
        # 1000 candidates: a raw minimum with a uniform field leaves the peak 0.0099.
        sharp = torch.full((1000,), .1 / 999, dtype=torch.float64)
        sharp[7] = .9
        fused = PeakMinimum(1000, dtype=torch.float64)
        fused.add(torch.full((1000,), 1e-3, dtype=torch.float64).log())
        fused.add(sharp.log())
        torch.testing.assert_close(fused.probability(), sharp)
        self.assertAlmostEqual(fused.peak, 1.)

    def test_idempotent_and_order_independent(self):
        fields = [log(.8, .15, .05), log(.6, .3, .1), log(.1, .5, .4)]
        outputs = []
        for order in itertools.permutations(fields + fields[:1]):
            fused = PeakMinimum(3, dtype=torch.float64)
            for field in order:
                fused.add(field)
            outputs.append(fused.probability())
        for other in outputs[1:]:
            torch.testing.assert_close(other, outputs[0], rtol=0, atol=0)

    def test_no_evidence_inside_own_box(self):
        xy = torch.tensor([[8., 8.], [24., 8.], [40., 8.]], dtype=torch.float64)
        inside = inside_box(xy, (0, 0), 16)
        self.assertEqual(inside.tolist(), [True, False, False])
        fused = PeakMinimum(3, dtype=torch.float64)
        fused.add(log(1e-9, .9, .1), inside)
        # The candidate inside the only informative box keeps the value one.
        torch.testing.assert_close(fused.minimum.exp(), torch.tensor([1., 1., .1 / .9], dtype=torch.float64))
        fused.add(log(.7, .2, .1))
        torch.testing.assert_close(fused.minimum.exp()[0], torch.tensor(1., dtype=torch.float64))
        self.assertEqual(int(fused.probability().argmax()), 0)

    def test_box_is_closed_and_dimension_free(self):
        corners = torch.tensor(list(itertools.product((0., 4.), repeat=3)))
        self.assertTrue(inside_box(corners, (0, 0, 0), 4).all())
        self.assertFalse(inside_box(corners + 4.001, (0, 0, 0), 4).any())

    def test_no_informative_window_is_the_uniform_prior(self):
        torch.testing.assert_close(PeakMinimum(5).probability(), torch.full((5,), .2))

    def test_exact_labels_are_never_removed(self):
        """A cell supported by every window survives; a cell excluded by one window does not."""
        rng = np.random.default_rng(2)
        for _ in range(50):
            supports = rng.random((4, 30)) < .5
            supports[:, 3] = True
            fused = PeakMinimum(30, dtype=torch.float64)
            for support in supports:
                fused.add(torch.tensor(support / support.sum()).log())
            np.testing.assert_array_equal(fused.probability().numpy() > 0, supports.all(0))

    def test_conflict_is_flagged_and_disjoint_support_has_no_distribution(self):
        fused = PeakMinimum(3, dtype=torch.float64)
        fused.add(log(.98, .01, .01))
        fused.add(log(.01, .01, .98))
        self.assertLess(fused.peak, .05)
        fused = PeakMinimum(2, dtype=torch.float64)
        fused.add(log(1., 0.))
        fused.add(log(0., 1.))
        self.assertIsNone(fused.probability())

    def test_belief_uses_tiles_boxes_conflicts_and_uncertainty(self):
        loc, belief = fixture()
        generator = torch.Generator().manual_seed(4)
        fields = {t: torch.randn(64, generator=generator).mul(2).log_softmax(0) for t in (0, 1, 9)}
        answers = {(0, t): (lp, torch.full((1, 1), .5), True) for t, lp in fields.items()}
        answers[(0, 2)] = (loc.prior, torch.ones(1, 1), False)
        probability = belief.update(0, [0, 1, 9, 2], answers)
        expected = torch.zeros(64)
        for t, lp in fields.items():
            ratio = relative_log(lp)
            ratio[t] = 0.                            # one candidate per tile: its own cell
            expected = torch.minimum(expected, ratio)
        torch.testing.assert_close(probability, expected.softmax(0))
        self.assertEqual(belief.conflict, float(expected.max().exp()) < .2)
        self.assertEqual(float(belief.entropy[0, 2]), 1.)
        for t, lp in fields.items():
            h = float(-(lp.exp() * lp).sum() / np.log(64))
            self.assertAlmostEqual(float(belief.entropy[t // 8, t % 8]), h, places=5)
        # A repeated tile adds no evidence.
        torch.testing.assert_close(belief.update(0, [0, 9], answers), probability, rtol=0, atol=0)

    def test_belief_conflict_flag_and_disjoint_hard_zeros(self):
        loc, belief = fixture(threshold=.5)
        a, b = torch.full((64,), .02 / 63), torch.full((64,), .02 / 63)
        a[20], b[50] = .98, .98
        belief.update(0, [0, 1], {(0, 0): (a.log(), torch.zeros(1, 1), True), (0, 1): (b.log(), torch.zeros(1, 1), True)})
        # Candidates 0 and 1 lie in one box each, so the other window judges them alone.
        self.assertTrue(belief.conflict)
        loc, belief = fixture()
        a, b = torch.zeros(64), torch.zeros(64)
        a[20], b[50] = 1., 1.
        answers = {(0, 2): (a.log(), torch.zeros(1, 1), True), (0, 3): (b.log(), torch.zeros(1, 1), True)}
        with self.assertRaises(FusionConflictError):
            belief.update(0, [2, 3], answers)
        with self.assertRaises(ValueError):
            Belief(loc, method='peak_minimum', consistency_threshold=0)


class ConsistencyTests(unittest.TestCase):
    def test_broad_and_sharp_fields_of_one_source_agree(self):
        broad = torch.full((1, 1000), 1e-3, dtype=torch.float64)
        narrow = torch.zeros(1, 1000, dtype=torch.float64)
        narrow[0, :10] = .1
        self.assertAlmostEqual(float((broad.sqrt() @ narrow.sqrt().T)[0, 0]), .1)     # Bhattacharyya overlap
        self.assertAlmostEqual(float(consistency(broad, narrow)[0, 0]), 1.)
        self.assertAlmostEqual(float(consistency(narrow, narrow.flip(1))[0, 0]), 0.)

    def test_symmetry(self):
        a, b = torch.rand(3, 20), torch.rand(4, 20)
        torch.testing.assert_close(consistency(a, b), consistency(b, a).T)

    def test_unique_matches_fuse_in_any_layer_order(self):
        fields = torch.tensor([[.9, .05, .05], [.05, .05, .9]], dtype=torch.float64)
        tracks = HypothesisTracks(.5)
        tracks.update(fields)
        events = tracks.update(fields.flip(0))
        self.assertEqual([e['event'] for e in events], ['matched_peak_minimum'] * 2)
        self.assertEqual(len(tracks.hypotheses), 2)
        torch.testing.assert_close(tracks.probabilities(), fields)

    def test_split_and_merge_are_ambiguous_and_veto_nothing(self):
        tracks = HypothesisTracks(.5)
        tracks.update(torch.tensor([[.9, .05, .05], [.05, .05, .9]], dtype=torch.float64))
        before = tracks.probabilities().clone()
        merged = tracks.update(torch.tensor([[.45, .1, .45]], dtype=torch.float64))      # both hypotheses
        self.assertEqual(merged[0]['event'], 'ambiguous_no_veto')
        split = tracks.update(torch.tensor([[.9, .05, .05], [.8, .1, .1]], dtype=torch.float64))
        self.assertEqual([e['event'] for e in split], ['ambiguous_no_veto'] * 2)         # one hypothesis, two layers
        torch.testing.assert_close(tracks.probabilities(), before, rtol=0, atol=0)
        self.assertEqual(len(tracks.ambiguous), 3)

    def test_incompatible_layer_starts_a_hypothesis_without_capacity(self):
        tracks = HypothesisTracks(.5)
        for row in torch.eye(12, dtype=torch.float64):
            tracks.update(row[None])
        self.assertEqual(len(tracks.hypotheses), 12)

    def test_constant_layer_is_neutral(self):
        tracks = HypothesisTracks(.5)
        tracks.update(torch.full((1, 4), .25, dtype=torch.float64), informative=[False])
        self.assertIsNone(tracks.probabilities())
        self.assertEqual(tracks.ambiguous, [])
        q = torch.tensor([[.95, .03, .01, .01]], dtype=torch.float64)
        tracks.update(q)
        torch.testing.assert_close(tracks.probabilities(), q)

    def test_window_box_does_not_veto_a_source_inside_it(self):
        tracks = HypothesisTracks(.3)
        tracks.update(torch.tensor([[.5, .4, .1]], dtype=torch.float64))
        tracks.update(torch.tensor([[.001, .9, .099]], dtype=torch.float64), inside=torch.tensor([True, False, False]))
        self.assertEqual(int(tracks.probabilities()[0].argmax()), 0)

    def test_summary_bound(self):
        fields = torch.rand(5, 40, dtype=torch.float64)
        fields /= fields.sum(1, keepdim=True)
        self.assertTrue((summary_map(fields) >= fields / 5 - 1e-15).all())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            HypothesisTracks(0)
        with self.assertRaises(ValueError):
            HypothesisTracks(.5).update(torch.tensor([[.8, .8]], dtype=torch.float64))


class RewardAndStateTests(unittest.TestCase):
    quality = dict(environment='frontier', reward_mode='quality', reward_map_weight=1., reward_mass_weight=.5,
                   reward_distance_scale=16., step_cost=.01)

    def test_quality_reward_is_independent_of_the_environment(self):
        p = torch.tensor([[.7, .2, .1]])
        squared = torch.tensor([[4., 400., 900.]])
        mass = torch.tensor([[.7, .9]])
        expected = .5 * (mass + 1e-8).log().mean() - torch.log1p(torch.tensor(2. / 16))
        torch.testing.assert_close(localization_score(p, squared, mass, self.quality)[0], expected)
        connected = dict(self.quality, environment='connected_view', edit_step_cost=.01)
        connected.pop('reward_mode')
        torch.testing.assert_close(localization_score(p, squared, mass, connected)[0], expected)
        self.assertEqual(reward_description(self.quality), reward_description(connected))

    def test_default_reward_is_unchanged(self):
        plain = dict(environment='frontier')
        self.assertFalse(quality_reward(plain))
        self.assertEqual(action_cost(dict(plain, step_cost=.5)), 0.)
        mass = torch.tensor([[.7, .9]])
        torch.testing.assert_close(localization_score(torch.ones(1, 1), torch.ones(1, 1), mass, plain)[0],
                                   (mass + 1e-8).log().mean())

    def test_every_action_including_stop_is_charged(self):
        self.assertAlmostEqual(episode_return(-2., -1., 4, self.quality), 1. - .04)

    def test_uncertainty_map_is_an_opt_in_state_channel(self):
        loc, belief = fixture()
        config = dict(environment='frontier', tile_size=16, max_steps=8, hidden=32)
        for flag, channels in ((False, 6), (True, 7)):
            c = dict(config, state_uncertainty=flag)
            context = SimpleNamespace(env=make_env(c, 128, Window(32, 32, 16), 1024), belief=belief)
            image, scalar, actions, legal = policy_inputs([context], loc)
            self.assertEqual(image.shape[1], channels)
            make_policy(c)(image, scalar, actions, legal)
        self.assertEqual(float(image[0, -1].min()), 1.)                                  # no field: maximal uncertainty


if __name__ == '__main__':
    unittest.main()
