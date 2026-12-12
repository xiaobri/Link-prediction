"""Two realizable histories with the same aggregate inputs and different path scores."""
import unittest

import numpy as np
import torch

from round7 import sparse
from round8 import memory
from round9 import paths
from round9.model import PathRanker


U, A, B, D, V = range(5)


def replay(h: int, mode: int = 0, same_time: bool = False) -> tuple[np.ndarray, ...]:
    # The six historical events differ only in the source of the fourth event.
    history = [[U, A, 1], [U, B, 2], [U, D, 3], [h, V, 4], [A, V, 5], [B, V, 6]]
    if same_time:
        history.extend([[U, V, 7], [A, V, 7]])
    rows = np.array([len(history)], np.int64)
    events = np.array(history + [[U, V, 7]], np.int32)
    weights = np.ones(len(events), np.float32)
    ids = np.array([[V]], np.int32)
    base = np.full((1, 1, 64), np.nan, np.float16)
    x = np.full((1, 1, 128), np.nan, np.float16)
    records = np.full((1, 1, 4, 16), 173, np.uint8)
    sparse.replay(events, weights, rows, 3, 5, mode, ids, base.view(np.uint16))
    memory.replay(events, weights, rows, 5, ids, base.view(np.uint16), x.view(np.uint16))
    paths.replay(events, rows, 5, ids, records)
    return base, x, records


class SeparationTests(unittest.TestCase):
    def test_equal_history_features_and_strict_query_time(self) -> None:
        for mode in range(3):
            with self.subTest(mode=mode):
                left, right = replay(A, mode), replay(B, mode)
                for a, b in zip(left[:2], right[:2]):
                    self.assertTrue(np.isfinite(a).all())
                    np.testing.assert_array_equal(a.view(np.uint16), b.view(np.uint16))
                # D is the most recent target, with no evidence to V. The two other
                # targets give three forward edges in total, the last one at t=6.
                x = left[1][0, 0]
                np.testing.assert_allclose(x[56:60], np.log1p([3, 0, 2, 1]), rtol=1e-3)
                self.assertEqual(x[61], 0)
                for h, original in [(A, left), (B, right)]:
                    for old, new in zip(original, replay(h, mode, same_time=True)):
                        np.testing.assert_array_equal(old, new)

    def test_equal_sums_after_quantization(self) -> None:
        # B and A retain original ranks 2 and 3. Only columns 5 and 6 swap.
        expected = np.zeros((4, 16), np.uint8)
        expected[0] = [255, 13, 8, 22, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 19]
        expected[1] = [255, 17, 8, 23, 8, 13, 13, 13, 0, 0, 0, 0, 0, 0, 0, 19]
        a = replay(A)[2][0, 0]
        b = replay(B)[2][0, 0]
        np.testing.assert_array_equal(a, expected)
        expected[:2, 5:7] = [[13, 13], [8, 8]]
        np.testing.assert_array_equal(b, expected)
        np.testing.assert_array_equal(a.sum(0), b.sum(0))

    @torch.no_grad()
    def test_one_silu_unit_separates_the_two_histories(self) -> None:
        left, right = replay(A), replay(B)
        x = torch.from_numpy(np.concatenate([left[1], right[1]])).float()
        raw = torch.from_numpy(np.concatenate([left[2], right[2]]))
        pooled, separate = PathRanker("pooled").eval(), PathRanker("paths").eval()
        for parameter in separate.parameters():
            parameter.zero_()
        # Add SiLU(rank + forward count) to the validity coordinate of the residual.
        separate.encoder[0].weight[0, [1, 6]] = 1
        separate.encoder[2].weight[0, 0] = 1
        # Read only that coordinate through the two increasing, positive SiLU stages.
        separate.scorer[0].weight[0, 128] = 1
        separate.scorer[3].weight[0, 0] = 1
        separate.scorer[5].weight[0, 0] = 1
        pooled.load_state_dict(separate.state_dict())

        z = raw.float() * separate.units
        self.assertTrue(torch.equal(z[0].sum(-2), z[1].sum(-2)))
        pre = separate.encoder[0](z)[:, 0, :, 0]
        expected = torch.tensor([[21, 30, 0, 0], [26, 25, 0, 0]]) / 24
        torch.testing.assert_close(pre, expected)
        by_path = separate.aggregate(raw)[:, 0]
        torch.testing.assert_close(by_path[:, 0], 2 + torch.nn.functional.silu(expected).sum(1))
        self.assertGreater(by_path[0, 0].item(), by_path[1, 0].item())
        by_sum = pooled.aggregate(raw)
        self.assertTrue(torch.equal(by_sum[0], by_sum[1]))
        pooled_score, path_score = pooled(x, raw), separate(x, raw)
        self.assertTrue(torch.equal(pooled_score[0], pooled_score[1]))
        self.assertGreater(path_score[0].item(), path_score[1].item())
