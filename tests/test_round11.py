import unittest
from unittest.mock import patch

import numpy as np
import torch

from round8.run import EPOCHS, SEEDS, statistics
from round10.model import EvidenceRanker
from round11.evaluate import seen_first
from round11.prepare import official_candidates, split_bounds
from round11.report import estimates
from round11.train import (ARMS, NEW, checkpoint, design, load, metadata, model_for,
                           optimize, panel, score)
from round11.verify import drift


class ProtocolTests(unittest.TestCase):
    def test_matched_updates_independent_sources_and_unique_checkpoints(self) -> None:
        original = ("review", "coin", "flight")
        files = set()
        for name in (*original, *NEW):
            for protocol, methods in ARMS.items():
                if protocol == "transfer" and name in NEW:
                    with self.assertRaises(ValueError):
                        design(protocol, name)
                    continue
                for method in methods:
                    for seed in SEEDS:
                        meta = metadata(protocol, name, method, seed, False)
                        if protocol == "transfer":
                            self.assertEqual(set(meta["sources"]), set(original)-{name})
                            self.assertEqual(meta["updates"], 3 * 256 * EPOCHS)
                            self.assertEqual((meta["passes"], meta["decay_after"]), (18, 6912))
                        else:
                            self.assertEqual(meta["sources"], (name,))
                            self.assertEqual((meta["updates"], meta["decay_after"]), (3072, 2304))
                        self.assertEqual(meta["updates"], len(meta["sources"]) * meta["passes"] * 256)
                        files.add(checkpoint(meta))
        self.assertEqual(len(files), 120)
        with self.assertRaises(ValueError):
            panel("coin", "val", "transfer", False)
        with self.assertRaises(ValueError):
            metadata("single", "review", "fixed", 1, False)

    def test_incompatible_or_incomplete_checkpoint_rejected(self) -> None:
        meta = metadata("transfer", "coin", "paths", 3, False)
        for saved in (dict(meta=meta, steps=(4608, 6144)),
                      dict(meta={**meta, "sources": ("review", "coin")}, steps=(6912, 9216))):
            with patch("round11.train.torch.load", return_value=saved):
                with self.assertRaises(ValueError):
                    load(meta)

    def test_optimizer_counts_real_cpu_steps(self) -> None:
        torch.manual_seed(31)
        graphs = [torch.randn(8, 3, 128) for _ in range(2)]
        hints = [torch.randint(0, 255, (8, 3, 8, 16), dtype=torch.uint8) for _ in graphs]
        for protocol, count in (("single", 1), ("transfer", 2)):
            for method in ARMS[protocol]:
                meta = metadata(protocol, "flight", method, 0, True)
                net, steps = optimize(meta, graphs[:count], hints[:count],
                                      *statistics(graphs[:count]))
                self.assertEqual(steps, (3*count, 4*count))
                self.assertTrue(all(torch.isfinite(p).all() for p in net.parameters()))

    def test_four_slots_match_original_even_with_eight_available(self) -> None:
        x = torch.randn(7, 4, 128)
        paths = torch.randint(1, 255, (7, 4, 8, 16), dtype=torch.uint8)
        a = model_for("paths").eval()
        b = EvidenceRanker("paths").eval()
        b.load_state_dict(a.state_dict())
        torch.testing.assert_close(score(a, "paths", x, paths), b(x, paths))
        base = model_for("base").eval()
        torch.testing.assert_close(score(base, "base", x, paths), base(x))


class SequenceTests(unittest.TestCase):
    def test_split_is_official_and_strict(self) -> None:
        e = np.array([[1, 2, 5], [2, 1, 5], [1, 3, 6], [2, 1, 7]], np.int32)
        self.assertEqual(split_bounds(e, np.array([0, 0, 1, 2])), (2, 3))
        for invalid in ([0, 1, 1, 2], [0, 0, 2, 1], [0, 0, 0, 2]):
            with self.assertRaises(ValueError):
                split_bounds(e, np.array(invalid))

    def test_test_negatives_preserve_duplicates_order_and_alignment(self) -> None:
        e = np.array([[1, 4, 5], [1, 2, 7], [2, 1, 7]], np.int32)
        neg = np.tile([[4, 1], [2, 3]], (1, 50))
        ids = official_candidates(e, 1, neg)
        np.testing.assert_array_equal(ids[:, 0], [2, 1])
        np.testing.assert_array_equal(ids[:, 1:], neg)
        with self.assertRaises(ValueError):
            official_candidates(e, 1, neg[::-1, :-1])
        neg[0, 0] = 5
        with self.assertRaises(ValueError):
            official_candidates(e, 1, neg)

    def test_positive_collision_and_empty_test_split_rejected(self) -> None:
        e = np.array([[1, 4, 5], [1, 2, 7]], np.int32)
        with self.assertRaisesRegex(ValueError, "Positive"):
            official_candidates(e, 1, np.full((1, 100), 2, np.int32))
        with self.assertRaises(ValueError):
            official_candidates(e, 2, np.empty((0, 100), np.int32))


class DiagnosticTests(unittest.TestCase):
    def test_seen_first_preserves_within_group_ties(self) -> None:
        scores = np.array([[5, 5, 8, 6], [9, 9, 1, 0], [1, 1, 1, 1]])
        seen = np.array([[1, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0]], bool)
        np.testing.assert_allclose(seen_first(scores, seen), [1/2.5, 1/3.5, 1/2.5])

    def test_clipping_uses_event_weight_and_strict_boundary(self) -> None:
        x = np.array([[8, -9], [4, 4]])
        stats = [(np.zeros(2), np.ones(2)), (np.zeros(2), np.ones(2)*.5)]
        fields, positives = drift(x, np.array([1, 3]), stats)
        np.testing.assert_allclose(fields, [[0, .25], [0, 0]])
        np.testing.assert_allclose(positives, [.25, 0])

    def test_paired_crossed_draws_keep_seed_and_event_weights(self) -> None:
        a = np.arange(20).reshape(5, 4)/100
        v = np.stack([a, a+.1])
        weights = np.array([1, 2, 1, 4])
        means, samples = estimates(v, weights, np.array([0, 0, 1, 2]), 0, ((1, 0),))
        np.testing.assert_allclose(means, np.average(v, weights=weights, axis=2))
        np.testing.assert_allclose(samples, .1, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
