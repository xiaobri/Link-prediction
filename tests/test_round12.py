import unittest

import numpy as np
import torch

from round5.data import ROOT
from round8.run import SEEDS
from round10.model import EvidenceRanker
from round11.train import EXTRA, NEW, checkpoint, metadata, model_for, score
from round12.mixer import MixerRanker
from round12.neighbors import age_index
from round12.online import clipping, select_stats, standardize
from round12.report import design
from round12.scaler import expanding


class ExtraFitTests(unittest.TestCase):
    def test_extra_fits_and_panels(self) -> None:
        files = set()
        originals = ("review", "coin", "flight")
        for protocol, graphs in (("single", NEW), ("transfer", originals)):
            for graph in graphs:
                for method in EXTRA[protocol]:
                    for seed in SEEDS:
                        meta = metadata(protocol, graph, method, seed, False)
                        files.add(checkpoint(meta))
                        if protocol == "transfer":
                            self.assertEqual(set(meta["sources"]), set(originals)-{graph})
                            self.assertEqual((meta["decay_after"], meta["updates"]), (6912, 9216))
                        else:
                            self.assertEqual(meta["sources"], (graph,))
                            self.assertEqual((meta["decay_after"], meta["updates"]), (2304, 3072))
        self.assertEqual(len(files), 50)
        with self.assertRaises(ValueError):
            metadata("single", "coin", "fixed", 0, False)
        with self.assertRaises(ValueError):
            metadata("transfer", "Flickr", "base", 0, False)

    def test_transfer_pooled_uses_four_slots(self) -> None:
        torch.manual_seed(4)
        net = model_for("pooled").eval()
        x = torch.randn(2, 5, 128)
        p = torch.randint(0, 256, (2, 5, 8, 16), dtype=torch.uint8)
        torch.testing.assert_close(score(net, "pooled", x, p), net(x, p[..., :4, :]))

    def test_weighting_identity_includes_valid_count(self) -> None:
        torch.manual_seed(6)
        rank = EvidenceRanker("rerank").double()
        for count in (0, 1, 3, 8):
            p = torch.zeros(8, 16, dtype=torch.uint8)
            p[:count] = torch.randint(1, 256, (count, 16), dtype=torch.uint8)
            z = p[:count]*rank.units
            h = rank.encoder(z)
            e = h[:, 0].exp()
            wide = z.sum(0)+h.sum(0)
            if count:
                weighted = z.sum(0)+count*(e[:, None]*h).sum(0)/e.sum()
                delta = sum((e[i]-e[j])*(h[i]-h[j]) for i in range(count) for j in range(i))
                torch.testing.assert_close(weighted, wide+delta/e.sum())
            else:
                weighted = wide
            torch.testing.assert_close(rank.aggregate(p), weighted)

    def test_contrasts_use_expected_arms(self) -> None:
        for name in ("review", "coin", "flight"):
            names, pairs = design("online", name)
            contrasts = [(names[i], names[j]) for i, j in pairs]
            self.assertIn(("online", "recency"), contrasts)
            self.assertIn(("online_seen", "online"), contrasts)
            self.assertEqual("field33" in names, name == "coin")


class StandardizationTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(44)
        self.history = rng.normal(size=(5, 4, 7)).astype(np.float16)
        self.stream = rng.normal(size=(8, 4, 7)).astype(np.float16)
        self.past = np.arange(5)
        self.times = np.array([5, 5, 6, 6, 6, 6, 6, 8])

    def test_strict_prefix_across_batches_matches_direct_recalculation(self) -> None:
        for batch in (1, 3, 32):
            starts, stats = expanding(self.history, self.past, self.stream, self.times, batch)
            np.testing.assert_array_equal(starts, [0, 2, 7])
            for start, (mean, scale) in zip(starts, stats):
                values = np.concatenate([self.history, self.stream[:start]]).astype(np.float64)
                np.testing.assert_allclose(mean, values.mean((0, 1)), rtol=1e-6)
                np.testing.assert_allclose(scale, 1/values.std((0, 1), ddof=1), rtol=1e-6)

    def test_invariant_to_label_position_current_timestamp_and_future(self) -> None:
        _, expected = expanding(self.history, self.past, self.stream, self.times)
        _, permuted = expanding(self.history[:, ::-1], self.past,
                                self.stream[:, [1, 3, 0, 2]], self.times)
        np.testing.assert_array_equal(expected, permuted)
        self.stream[2:] = 100
        _, altered = expanding(self.history, self.past, self.stream, self.times, 3)
        np.testing.assert_array_equal(expected[:2], altered[:2])
        self.assertFalse(np.array_equal(expected[2], altered[2]))

    def test_rejects_warmup_overlap_and_unsorted_times(self) -> None:
        for times in (self.times-1, self.times[::-1]):
            with self.assertRaises(ValueError):
                expanding(self.history, self.past, self.stream, times)
        _, stats = expanding(self.history*0, self.past, self.stream, self.times)
        np.testing.assert_array_equal(stats[0, 1], 25.)

    def test_removing_one_clip_preserves_all_source_moments(self) -> None:
        source = torch.stack([torch.ones(128), torch.full((128,), 2.)])
        params = select_stats("unclip33", source, torch.zeros(2, 2, 128))
        x = torch.full((2, 3, 128), 10., dtype=torch.float16)
        x[1, :, 33] = -10
        y = standardize(x, params, "unclip33")
        torch.testing.assert_close(y[:, 0, 33], torch.tensor([18., -22.]))
        y[..., 33] = 8
        self.assertTrue((y == 8).all())
        counts = clipping(x[:, 0].numpy(), params.numpy(), np.ones(2), "unclip33")
        self.assertEqual(counts[33], 0)
        self.assertEqual(counts[-1], 2)

    def test_field_control_and_weighted_clipping(self) -> None:
        source, target = torch.ones(2, 128), torch.full((2, 2, 128), 3.)
        field = select_stats("field33", source, target)
        torch.testing.assert_close(field[:, :, 33], target[:, :, 33])
        field[:, :, 33] = 1
        torch.testing.assert_close(field, source.expand_as(field))
        self.assertTrue((target == 3).all())
        values = np.array([[8, -9], [5, 1], [100, 100]])
        stats = np.array([[0, 0], [1, 1]])
        np.testing.assert_array_equal(clipping(values, stats, np.array([5., 3., 0.])), [0, 5, 5])


class MixerTests(unittest.TestCase):
    def test_age_lookup_counts_incident_edges_and_excludes_simultaneous_events(self) -> None:
        events = np.array([[1, 2, 3], [1, 3, 3], [4, 1, 7], [1, 4, 7], [2, 1, 10]])
        nodes = np.array([[1, 2, 4], [1, 2, 4]])
        ages, ids = age_index(events, nodes, np.array([7, 10]), 3)
        np.testing.assert_array_equal(ages[ids], [[[0, 4, 4], [0, 0, 4], [0, 0, 0]],
                                                   [[7, 3, 3], [0, 0, 7], [0, 3, 3]]])

    @unittest.skipUnless((ROOT / "vendor/TGB-Seq/examples/models/GraphMixer.py").exists(),
                         "Requires pinned TGB-Seq examples")
    def test_vectorized_mixer_matches_upstream_and_both_arms_backpropagate(self) -> None:
        torch.manual_seed(3)
        model = MixerRanker("pooled").eval()
        from utils.utils import NeighborSampler

        adjacency = [[], [(1, 1, 1), (1, 1, 3), (1, 1, 5)]]
        model.backbone.neighbor_sampler = NeighborSampler(adjacency, "recent")
        expected = model.backbone.compute_node_temporal_embeddings(
            np.array([1, 1, 1]), np.array([1, 5, 7]))
        ages = torch.zeros(3, 20)
        ages[1, -2:] = torch.tensor([4, 2])
        ages[2, -3:] = torch.tensor([6, 4, 2])
        torch.testing.assert_close(model.encode(ages), expected)
        torch.manual_seed(3)
        paths = MixerRanker("paths").eval()
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, paths.state_dict()[key])
        p = torch.randint(1, 255, (1, 2, 4, 16), dtype=torch.uint8)
        for arm in (model, paths):
            output = arm(arm.encode(ages).unsqueeze(0), p)
            self.assertEqual(output.shape, (1, 2))
            output.sum().backward()
            self.assertGreater(arm.encoder[0].weight.grad.abs().sum().item(), 0.)
            self.assertGreater(arm.backbone.projection_layer.weight.grad.abs().sum().item(), 0.)
