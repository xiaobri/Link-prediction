import unittest

import torch

from round9.model import PathRanker


class PathRankerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(501)
        self.x = torch.randn(3, 5, 128)
        self.x[:, :, 112:] = torch.randn(3, 1, 16)
        self.paths = torch.randint(0, 180, (3, 5, 4, 16), dtype=torch.uint8)
        self.paths[..., 0] = 255
        self.paths[:, :, -1] = 0

    def test_padding_and_order(self) -> None:
        for variant in ("paths", "pooled"):
            model = PathRanker(variant).eval()
            p = self.paths
            torch.testing.assert_close(model.aggregate(p), model.aggregate(p[:, :, :-1]))
            torch.testing.assert_close(model.aggregate(p), model.aggregate(p[:, :, [2, 3, 1, 0]]))
            self.assertFalse(model.aggregate(torch.zeros_like(p)).any())
            original = model(self.x, p)
            ix = [3, 0]
            torch.testing.assert_close(original[:, ix], model(self.x[:, ix], p[:, ix]))

    def test_path_associations_not_visible_in_marginal_sums(self) -> None:
        pooled, paths = PathRanker("pooled"), PathRanker("paths")
        paths.load_state_dict(pooled.state_dict())
        # Pair the higher transition count with either the recent or the older neighbor.
        a = self.paths.clone()
        a[:, :, 0, 10] = 60
        a[:, :, 1, 10] = 8
        b = a.clone()
        b[:, :, :2, 10] = a[:, :, [1, 0], 10]
        torch.testing.assert_close(pooled.aggregate(a), pooled.aggregate(b))
        self.assertGreater((paths.aggregate(a) - paths.aggregate(b)).abs().max(), .001)

    def test_encoder_gradients_and_finite_scores(self) -> None:
        for variant in ("paths", "pooled"):
            model = PathRanker(variant)
            scores = model(self.x, self.paths)
            self.assertEqual(scores.shape, (3, 5))
            self.assertTrue(scores.isfinite().all())
            (scores.logsumexp(1) - scores[:, 0]).mean().backward()
            for p in model.encoder.parameters():
                self.assertTrue(p.grad.isfinite().all())
                self.assertGreater(p.grad.norm(), 0)


if __name__ == "__main__":
    unittest.main()
