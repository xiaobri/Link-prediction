import unittest

import torch

from round8.model import SharedRanker
from round8.run import arms, evaluate, ranker, statistics


class SharedRankerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(32)
        self.x = torch.randn(4, 7, 128)
        self.x[:, :, 112:] = torch.randn(4, 1, 16)

    def test_independent_candidate_scores(self) -> None:
        for variant in ("adaptive", "static"):
            model = SharedRanker(variant).eval()
            scores = model(self.x)
            torch.testing.assert_close(scores[:, [5, 0, 4]], model(self.x[:, [5, 0, 4]]))
            torch.testing.assert_close(scores[:, 3:4], model(self.x[:, 3:4]))
            changed = self.x.clone()
            changed[:, 0, :112] *= 100
            torch.testing.assert_close(scores[:, 1:], model(changed)[:, 1:])

    def test_kernel_conditioning_and_parameter_budget(self) -> None:
        a, b = SharedRanker("adaptive"), SharedRanker("static")
        b.load_state_dict(a.state_dict())
        for model in (a, b):
            weights = model.kernels(self.x[:, 0, 112:])
            self.assertTrue(torch.all(weights > 0))
            torch.testing.assert_close(weights.sum(-2), torch.ones(4, 2, 8))
            self.assertEqual(model.adaptive, bool((weights[0] != weights[1]).any()))
            z = model(self.x)
            (z.logsumexp(1) - z[:, 0]).mean().backward()
            self.assertTrue(torch.isfinite(model.gate[-1].bias.grad).all())
            self.assertGreater(model.gate[-1].bias.grad.norm().item(), 0)
            self.assertEqual(model.adaptive, bool(model.gate[0].weight.grad.norm() > 0))

    def test_validation_control_cannot_enter_test_or_regular_training(self) -> None:
        self.assertEqual(arms(False), ("static", "adaptive"))
        self.assertEqual(arms(True), ("without_paths",))
        self.assertTrue(ranker("without_paths").adaptive)
        with self.assertRaisesRegex(ValueError, "validation-only"):
            evaluate("test", False, without_paths=True)

    def test_common_normalizer(self) -> None:
        y = torch.ones(8, 3, 128)
        mu, scale = statistics([self.x, y])
        expected = torch.cat([self.x[0, [0, 1, -1]], torch.ones(6, 128)])
        torch.testing.assert_close(mu, expected.mean(0))
        torch.testing.assert_close(scale, expected.std(0).clamp_min(.04).reciprocal())


if __name__ == "__main__":
    unittest.main()
