import unittest
from unittest.mock import patch

import numpy as np
import torch

from round8.run import SEEDS
from round11.train import schedule
from round13.model import CompressedRanker, pack
from round15.extra_inputs import count_fields
from round15.small_fit import predict
from round16.small_model import frozen, score, shared


class FrozenSmallModelTests(unittest.TestCase):
    def test_shared_destinations_can_occupy_different_positions(self) -> None:
        old = np.array([[9, 2, 4], [3, 7, 8]], np.int32)
        new = np.array([[9, 5, 2], [3, 6, 0]], np.int32)
        rows, a, b = shared(old, new)
        np.testing.assert_array_equal(rows, [0, 0, 1])
        np.testing.assert_array_equal(old[rows, a], [2, 9, 3])
        np.testing.assert_array_equal(old[rows, a], new[rows, b])
        new[1, 1] = 3
        with self.assertRaises(ValueError):
            shared(old, new)

    def test_partial_final_batch_reproduces_pointwise_model_and_counts(self) -> None:
        rng = np.random.default_rng(16)
        x = rng.random((7, 101, 128)).astype(np.float16)
        x[:, :, 112:] = x[:, :1, 112:]
        raw = rng.integers(0, 256, (7, 101, 8, 16), dtype=np.uint8)
        raw[:, :, :, 0] = 255
        raw[::2, :, 3:] = 0
        mean = torch.zeros(128)
        scale = torch.ones(128)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(16)
            nets = [CompressedRanker("sum8").eval() for _ in range(2)]
        counts, logits = score(x, raw, nets, mean, scale, batch=3)
        np.testing.assert_array_equal(counts, count_fields(x, raw))
        self.assertEqual(logits.shape, (2, 7, 101))
        for net, z in zip(nets, logits, strict=True):
            ref = predict(net, torch.from_numpy(x), pack(torch.from_numpy(raw)), mean, scale)
            np.testing.assert_allclose(z, ref, rtol=1e-5, atol=1e-6)

    def test_checkpoints_require_the_correct_stream_boundary_and_seed(self) -> None:
        graph = "Reddit"
        events = np.zeros((20, 3), np.int64)
        events[:, 2] = 2_678_390_000 + np.arange(len(events)) // 2
        checkpoints = []
        for seed in SEEDS:
            meta = schedule("single", graph, "sum8", seed, False, (graph,))
            meta.update(version=15, packed=True, train_end=14, cut=10, replace=True)
            checkpoints.append(dict(meta=meta, steps=(2304, 3072),
                                    model=CompressedRanker("sum8").state_dict(),
                                    mean=torch.zeros(128), scale=torch.ones(128)))
        with patch("round16.small_model.torch.load", side_effect=checkpoints):
            nets, _, _ = frozen(graph, events, 14, "cpu")
            self.assertEqual(len(nets), len(SEEDS))
            self.assertTrue(all(not net.training for net in nets))
        with patch("round16.small_model.torch.load", return_value=checkpoints[1]):
            with self.assertRaises(ValueError):
                frozen(graph, events, 14, "cpu")
        with patch("round16.small_model.torch.load", return_value=checkpoints[0]):
            with self.assertRaises(ValueError):
                frozen(graph, events, 12, "cpu")
