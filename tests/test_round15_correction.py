import unittest

import torch

from round15 import counts
from round15.correction import (
    ARMS, CONTROL, NAMES, SIZES, features, fit_validation, fixed_mixture,
    gap, mixture, panel, rr, score, select_weight,
)


def combine(contrib: torch.Tensor, restart: torch.Tensor | float = 0.) -> torch.Tensor:
    return torch.stack((contrib.sum(-1) + restart, contrib.amax(-1),
                        contrib.square().sum(-1)), dim=-1)


class CorrectionTests(unittest.TestCase):
    def test_certificate_under_shared_neighbor_removal_is_sufficient_only(self) -> None:
        # Each row is a list, each column within a candidate is a delivering neighbor.
        contributions = torch.tensor([[[.20, .20, .20], [.17, .03, .02], [.06, .09, .01]],
                                      [[.30, .05, .05], [.28, .04, .03], [.07, 0., 0.]]],
                                     dtype=torch.float64)
        raw, largest, _ = combine(contributions).unbind(-1)
        cert = gap(raw, largest) > 0.
        self.assertEqual(cert.tolist(), [[True, False, False], [False, False, False]])
        # The second winner survives too, as its rival also loses mass.
        for neighbor in contributions.unbind(-1):
            self.assertTrue((gap(raw - neighbor)[:, 0] > 0).all())

    def test_restart_is_immutable_and_duplicate_maxima_are_unprotected(self) -> None:
        flow = torch.tensor([[[.5, 0., 0.], [.25, .25, .0625], [0., 0., 0.]],
                             [[.5, .25, .125], [.5, .25, .125], [0., 0., 0.]]])
        x = torch.zeros((2, 3))
        data = panel(flow, x, x)
        self.assertEqual(data.protected[0, 0], .5)
        self.assertTrue((data.protected[1] < 0).all())
        self.assertEqual(data.survival.tolist(), [[1., 0., 0.], [.5, .5, 0.]])
        self.assertTrue(data.survival.equal(data.diversity))
        self.assertAlmostEqual(rr(data.raw)[1].item(), 2/3)
        self.assertTrue((gap(data.p)[1, :2] == 0.).all())

    def test_no_mass_falls_back_to_temporal_scores_and_grid_is_stable(self) -> None:
        data = panel(torch.zeros((2, 3, 3)), torch.tensor([[1., 2., 1.], [0., 0., 0.]]),
                     torch.zeros((2, 3)))
        for use_age in (False, True):
            self.assertEqual(select_weight(data, use_age), 0.)
            for weight in (0., .5, 1.):
                torch.testing.assert_close(fixed_mixture(data, weight, use_age), data.q)
        self.assertTrue(torch.isfinite(features(data)).all())
        self.assertTrue((data.protected == 0.).all())

    def test_age_odds_and_grid_tie_break(self) -> None:
        flow = combine(torch.tensor([[[0.], [1.]]]))
        data = panel(flow, torch.tensor([[2., -2.]]), torch.tensor([[.25, .75]]))
        self.assertEqual(select_weight(data, False), .52)
        torch.testing.assert_close(mixture(data, .5, True),
                                   (1 - data.age) * data.p + data.age * data.q)
        torch.testing.assert_close(mixture(data, 1., True), data.q)

    def test_nested_corrections_and_permutation_equivariance(self) -> None:
        rng = torch.Generator().manual_seed(1222)
        flow = combine(torch.rand((24, 5, 3), generator=rng, dtype=torch.float64) / 15)
        z = torch.randn((24, 5), generator=rng)
        age = torch.rand((24, 5), generator=rng)
        data = panel(flow, z, age)
        matched, full = counts.augment(data, torch.rand((24, 5, 3), generator=rng))
        self.assertEqual((matched.shape[-1], full.shape[-1]), (19, 25))
        torch.testing.assert_close(full[..., :len(NAMES)], features(data))
        torch.testing.assert_close(matched[..., :len(CONTROL)], full[..., :len(CONTROL)])
        torch.testing.assert_close(matched[..., len(CONTROL):], full[..., len(NAMES):])
        fit = fit_validation(data)
        losses = [fit["models"][k]["loss"] for k in SIZES]
        self.assertTrue(all(a >= b - 1e-10 for a, b in zip(losses, losses[1:])))
        old = score(data, fit)
        perm = [4, 0, 1, 3, 2]
        new = score(panel(flow[:, perm], z[:, perm], age[:, perm]), fit)
        self.assertEqual(tuple(new), ARMS)
        for k in ARMS:
            torch.testing.assert_close(old[k][:, perm], new[k])

    def test_single_candidate_rejected(self) -> None:
        with self.assertRaises(ValueError):
            panel(torch.zeros((1, 1, 3)), torch.zeros((1, 1)), torch.zeros((1, 1)))
