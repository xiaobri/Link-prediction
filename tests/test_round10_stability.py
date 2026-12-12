import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from round10 import stability
from round10.report import PAIRS, SEEDS, bootstrap


class StabilityTests(unittest.TestCase):
    def test_mask_keeps_multiplicity_and_drops_unrepresented_blocks(self) -> None:
        times = np.array([10, 10, 11, 12])
        counts = np.array([1, 4, 7, 2])
        mask = np.array([True, False, False, True])
        values = np.array([[1., 1., 1., .5], [.5, 1., 1., .25], [1., .5, .5, 1.]])
        with (patch.object(stability, "calendar", return_value=(times, counts)),
              patch.object(stability, "subsets", return_value={"first": mask}),
              patch.object(np, "load", side_effect=values.repeat(3, axis=0))):
            mass, weights = stability.block_totals("coin", "transfer", "test", "first")
        np.testing.assert_array_equal(weights, [1, 2])
        np.testing.assert_allclose(mass[0, 0], [-.5, -.5])
        np.testing.assert_allclose(mass[1, 2], [0., 1.])

    def test_crossed_totals_match_explicit_event_expansion(self) -> None:
        blocks = np.array([10, 10, 30, 40])
        mult = np.array([3, 1, 1, 2])
        rr = 1 / np.random.default_rng(41).integers(1, 7, size=(3, 3, 4))
        with (patch.object(stability, "calendar", return_value=(blocks, mult)),
              patch.object(np, "load", side_effect=rr.reshape(-1, 4))):
            mass, counts = stability.block_totals("coin", "transfer", "test")
        np.testing.assert_array_equal(counts, [4, 1, 2])
        seeds = np.array([[2, 2, 1], [0, 1, 0], [2, 2, 2], [0, 1, 2]])
        draws = stability.crossed(mass, counts, seeds, np.random.default_rng(7))
        sampled_blocks = np.random.default_rng(7).choice(np.unique(blocks), size=(4, 3))
        events = np.repeat(np.arange(len(blocks)), mult)
        for k, (fit, sample) in enumerate(zip(seeds, sampled_blocks, strict=True)):
            ids = np.concatenate([events[blocks[events] == b] for b in sample])
            means = rr[:, fit][:, :, ids].mean(axis=(1, 2))
            expected = [means[i] - means[j] for i, j in PAIRS]
            np.testing.assert_allclose(draws[:, k], expected, atol=1e-14)

    def test_no_seed_variation_recovers_time_only_draws(self) -> None:
        means = np.array([[1., .5, .1], [.5, .25, .5], [1., .2, .5]])
        weights = np.array([4., 2., 7.])
        blocks = np.arange(3)
        delta = np.stack([(means[i] - means[j]) * weights for i, j in PAIRS])
        mass = np.repeat(delta[:, None, :], 5, axis=1)
        seeds = stability.seed_draws("joint", 0)
        draws = stability.crossed(mass, weights, seeds, np.random.default_rng(717))
        expected = bootstrap(means, blocks, weights, np.random.default_rng(717))
        np.testing.assert_allclose(draws, expected, atol=1e-14)

    def test_shared_fits_cancel_in_joint_macro_only(self) -> None:
        for protocol in ("joint", "transfer"):
            n = len(SEEDS[protocol])
            effects = np.linspace(-.25, .25, n)[None, :, None]
            mass = np.concatenate([effects, 2 * effects, effects])
            # Opposite effects in two graphs with unequal event counts.
            panels = [(mass, np.array([1.])), (-9 * mass, np.array([9.])),
                      (np.zeros_like(mass), np.array([2.]))]
            with (patch.object(stability, "block_totals", side_effect=panels),
                  patch.object(stability, "summarize") as summary,
                  contextlib.redirect_stdout(io.StringIO())):
                stability.report(protocol, "test")
            name, estimate, samples = summary.call_args.args
            self.assertEqual(name, "macro")
            np.testing.assert_allclose(estimate, 0., atol=1e-14)
            if protocol == "joint":
                np.testing.assert_allclose(samples, 0., atol=1e-14)
            else:
                self.assertTrue(np.all(samples.std(axis=1) > 0))

    def test_transfer_validation_is_unavailable(self) -> None:
        with self.assertRaises(ValueError):
            stability.report("transfer", "val")
