import unittest

import torch

from round10.model import EvidenceRanker
from round11.train import optimize
from round13.combine import combine
from round13.evaluate import ranks_file
from round13.export import rows
from round13.model import CompressedRanker, pack
from round13.train import checkpoint, metadata, model_for


class CompressionTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(37)
        self.x = torch.randn(6, 4, 128)
        self.x[:, :, 112:] = self.x[:, :1, 112:].clone()
        self.p = torch.randint(256, (6, 4, 8, 16), dtype=torch.uint8)
        self.p[..., 0] = 255

    def test_exact_stats_quarter_cache_even_at_maximum(self) -> None:
        self.p[0] = 255
        packed = pack(self.p)
        self.assertEqual(packed.nbytes * 4, self.p.nbytes)
        torch.testing.assert_close(packed.float(), self.p.float().sum(-2), atol=0, rtol=0)
        torch.testing.assert_close(pack(self.p.flip(-2)), packed, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            pack(self.p[..., :4, :])
        with self.assertRaises(ValueError):
            pack(self.p.float())

    def test_unchanged_encoder_and_singleton(self) -> None:
        torch.manual_seed(5)
        full = EvidenceRanker("fixed").eval()
        self.p[:, :, 1:] = 0
        self.p[:, 0] = 0
        for mode in ("sum8", "mean8"):
            torch.manual_seed(5)
            net = CompressedRanker(mode).eval()
            torch.testing.assert_close(net.state_dict(), full.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(net(self.x, pack(self.p)), full(self.x, self.p))
            self.assertFalse(net.aggregate(pack(self.p))[:, 0].any())

    def test_equal_records_are_exact_for_scaled_mean(self) -> None:
        full = EvidenceRanker("fixed").eval()
        net = CompressedRanker("mean8").eval()
        net.load_state_dict(full.state_dict())
        for count in range(9):
            raw = self.p[:, :, :1].expand_as(self.p).clone()
            raw[..., count:, :] = 0
            torch.testing.assert_close(net.aggregate(pack(raw)), full.aggregate(raw))
        # Nonidentical records may differ even when their shared sum matches.
        raw = self.p.clone()
        raw[..., :2, 1] = 100
        alt = raw.clone()
        alt[..., 0, 1], alt[..., 1, 1] = 0, 200
        torch.testing.assert_close(pack(raw), pack(alt))
        self.assertFalse(torch.allclose(full.aggregate(raw), full.aggregate(alt)))

    def test_schedule_sources_and_saved_names(self) -> None:
        transfer = metadata("review", "mean8", 3, False)
        local = metadata("review", "mean8", 3, False, True)
        self.assertEqual(transfer["sources"], ("coin", "flight"))
        self.assertEqual(local["sources"], ("review",))
        self.assertEqual(transfer["updates"], 9216)
        self.assertEqual(local["updates"], 3072)
        self.assertNotEqual(checkpoint(transfer), checkpoint(local))
        self.assertNotEqual(ranks_file("review", "fixed", 3), ranks_file("review", "fixed", 3, True))
        self.assertEqual(metadata("Yelp", "fixed", 1, False)["sources"], ("Yelp",))
        with self.assertRaises(ValueError):
            metadata("Taobao", "base", 0, False, True)
        with self.assertRaises(ValueError):
            metadata("review", "base", 0, False)
        for method in ("mean8", "sum8"):
            meta = metadata("Yelp", method, 0, True)
            net, steps = optimize(meta, [self.x], [pack(self.p)], torch.zeros(128),
                                  torch.ones(128), factory=model_for)
            self.assertEqual(steps, (3, 4))
            self.assertTrue(all(w.grad is not None and w.grad.isfinite().all() for w in net.parameters()))

    def test_mixture_is_position_independent_and_handles_zero(self) -> None:
        z = torch.tensor([[2., 1., 1., 0.], [0., 0., 0., 0.]])
        p = torch.tensor([[0., 0., 0., 0.], [1., 2., 1., 0.]])
        perm = [3, 0, 2, 1]
        y = combine(z, p)
        torch.testing.assert_close(y[0], z[0].double())
        torch.testing.assert_close(y[1], torch.tensor([.25, .375, .25, .125], dtype=torch.double))
        torch.testing.assert_close(combine(z[:, perm], p[:, perm]), y[:, perm])

    def test_export_distinguishes_sample_and_fixed_diffusion(self) -> None:
        data = {"all": dict(events=4096, queries=4096, blocks=2, mrr={
            "ppr": dict(mean=.75, sd=0., seeds=[.75]*5),
            "sum8": dict(mean=.5, sd=0., seeds=[.5]*5)},
            contrasts={"sum8-ppr": dict(mean=-.25, wins=0, interval=[-.3, -.2])})}
        ppr, neural, delta = rows("Yelp", "sample", data)
        self.assertEqual(ppr["panel"], "sample")
        self.assertNotIn("seed0", ppr)
        self.assertEqual(neural["seed4"], .5)
        self.assertEqual(delta["low"], -.3)
        data["all"]["contrasts"]["sum8-ppr"]["mean"] = .25
        with self.assertRaises(AssertionError):
            rows("Yelp", "sample", data)
