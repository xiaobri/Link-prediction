import unittest

import torch

from round9.model import PathRanker
from round9.stress import rotate


class AssociationTests(unittest.TestCase):
    def test_column_sums_padding_and_pooled_invariance(self) -> None:
        torch.manual_seed(42)
        p = torch.randint(1, 255, (1, 5, 4, 16), dtype=torch.uint8)
        for i in range(5):
            p[:, i, i:] = 0
        permuted = rotate(p)
        torch.testing.assert_close(permuted[..., :6], p[..., :6])
        torch.testing.assert_close(permuted.sum(2), p.sum(2))
        for i in range(5):
            torch.testing.assert_close(permuted[:, i, i:], p[:, i, i:])
            torch.testing.assert_close(permuted[:, i, :i, 6:], p[:, i, :i, 6:].roll(-1, 1))
        m = PathRanker("pooled").eval()
        torch.testing.assert_close(m.aggregate(p), m.aggregate(permuted))


if __name__ == "__main__":
    unittest.main()
