import unittest

import torch

from round9.model import PathRanker
from round10.model import EvidenceRanker, priorities
from round10.run import checkpoint, evaluate, metadata, sources


class RerankingTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(10)
        self.paths = torch.randint(0, 190, (4, 3, 8, 16), dtype=torch.uint8)
        self.paths[..., 0] = 255
        self.paths[0] = 0
        self.paths[1, :, 1:] = 0
        self.paths[2, :, 5:] = 0
        self.x = torch.randn(4, 3, 128)
        self.x[:, :, 112:] = torch.randn(4, 1, 16)
        self.net = EvidenceRanker("rerank").eval()

    def test_mass_padding_and_priorities(self) -> None:
        valid = self.paths[..., 0].bool()
        messages = self.net.encoder(self.paths.float() * self.net.units)
        weights = priorities(messages, valid)
        torch.testing.assert_close(weights.sum(-1), valid.sum(-1).float())
        self.assertEqual(weights[~valid].count_nonzero(), 0)
        self.assertTrue(torch.equal(weights[1, :, 0], torch.ones(3)))
        torch.testing.assert_close(priorities(torch.zeros_like(messages), valid), valid.float())
        self.assertTrue(torch.isfinite(weights).all())

    def test_initial_state_and_four_slot_compatibility(self) -> None:
        for variant in ("paths", "fixed", "rerank"):
            torch.manual_seed(31)
            net = EvidenceRanker(variant).eval()
            torch.manual_seed(31)
            old = PathRanker("paths").eval()
            torch.testing.assert_close(net.state_dict(), old.state_dict(), atol=0, rtol=0)
            self.assertEqual(sum(p.numel() for p in net.parameters()), 24417)
            if variant != "rerank":
                width = 4 if variant == "paths" else 8
                torch.testing.assert_close(net(self.x, self.paths),
                                           old(self.x, self.paths[..., :width, :]))

    def test_record_permutation_and_candidate_independence(self) -> None:
        scores = self.net(self.x, self.paths)
        shuffled = self.paths[:, :, torch.randperm(8)]
        torch.testing.assert_close(self.net(self.x, shuffled), scores)
        torch.testing.assert_close(self.net(self.x[:, 2:], self.paths[:, 2:]), scores[:, 2:])
        altered = self.paths.clone()
        altered[:, 1:] = 0
        torch.testing.assert_close(self.net(self.x, altered)[:, 0], scores[:, 0])

    def test_pairwise_identity_and_singleton_invariance(self) -> None:
        fixed = EvidenceRanker("fixed").eval()
        fixed.load_state_dict(self.net.state_dict())
        warm = self.net.aggregate(self.paths)
        cold = fixed.aggregate(self.paths)
        torch.testing.assert_close(warm[:2], cold[:2], rtol=0, atol=0)
        for i in (2, 3):
            raw = self.paths[i, 0]
            h = self.net.encoder(raw[raw[:, 0] != 0].float() * self.net.units)
            unnormalized = h[:, 0].exp()
            formula = sum((unnormalized[a] - unnormalized[b]) * (h[a] - h[b])
                          for a in range(len(h)) for b in range(a)) / unnormalized.sum()
            torch.testing.assert_close(warm[i, 0] - cold[i, 0], formula)
            self.assertGreater(formula[0].item(), 0)

    def test_finite_gradients_including_all_empty(self) -> None:
        self.net(self.x, self.paths).sum().backward()
        for parameter in self.net.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(self.net.encoder[-1].weight.grad[0].abs().sum().item(), 0)


class TransferTests(unittest.TestCase):
    def test_exclusion_and_disjoint_artifacts(self) -> None:
        targets = sources(None)
        self.assertEqual(len(targets), 3)
        files = set()
        for target in targets:
            meta = metadata(target, "paths", 1, False)
            self.assertEqual(set(meta["sources"]), set(targets) - {target})
            self.assertEqual(meta["excluded"], target)
            for smoke in (False, True):
                files.add(checkpoint(target, "paths", 1, smoke))
        self.assertEqual(len(files), 6)
        with self.assertRaises(ValueError):
            sources("unknown")

    def test_transfer_cannot_validate_on_target(self) -> None:
        with self.assertRaises(ValueError):
            evaluate("flight", "transfer", "val", ("rerank",), range(1), False)
