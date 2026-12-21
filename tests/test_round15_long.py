"""Run the CUDA comparisons with LP_TEST_CUDA=1 on a CUDA development host."""
import os
import unittest

import numpy as np

from round13.ppr import Config
from round15.audit import reference
from round15.long import CONFIGS, index, predict


class LongPanelTests(unittest.TestCase):
    def test_parallel_events_share_one_pair_and_activate_strictly_after_ties(self) -> None:
        events = np.array([[2, 0, 0], [2, 2, 1], [0, 2, 1], [0, 2, 1],
                           [1, 0, 3], [0, 2, 4]], dtype=np.int32)
        times = np.array([0, 1, 1, 3, 4], dtype=np.int32)
        ptr, active, weights, adj, rows, segments, offsets = index(events, times, 4, 1.)
        np.testing.assert_array_equal(ptr, [0, 1, 4])
        np.testing.assert_array_equal(active, [4, 1, 3, 3])
        np.testing.assert_allclose(weights, [.5, .0625, .125, .125])
        np.testing.assert_array_equal(adj, [[1, 0], [2, 1], [0, 0], [0, 1]])
        np.testing.assert_array_equal(rows, [0, 2, 3, 4, 4])
        np.testing.assert_array_equal(segments, [[0, 2], [2, 3], [3, 4]])
        np.testing.assert_array_equal(offsets, [0, 1, 2, 3, 3])

    def test_zero_history_keeps_only_restart_without_cuda(self) -> None:
        events = np.array([[0, 0, 0], [1, 2, 1], [1, 0, 1]], np.int32)
        rows = np.array([0, 2], np.int64)
        ids = np.array([[0, 1], [1, 0]], np.int32)
        for cfg in CONFIGS.values():
            flow = predict(events, rows, ids, cfg)
            np.testing.assert_array_equal(flow[:, 0, 0], cfg.restart)
            np.testing.assert_array_equal(flow[:, 1, 0], 0.)
            np.testing.assert_array_equal(flow[..., 1:], 0.)

    def test_reject_invalid_settings_and_permuted_queries(self) -> None:
        events = np.array([[0, 1, 0], [1, 2, 10]], np.int32)
        rows = np.arange(2, dtype=np.int64)
        ids = np.array([[0, 1], [1, 0]], np.int32)
        with self.assertRaises(ValueError):
            predict(events, rows[::-1], ids, CONFIGS["coin"])
        for cfg in (Config(1, .5, 3, "last"), Config(1, 1., 3, "sum"),
                    Config(1e-9, .5, 3, "sum"), Config(None, .5, 3, "sum")):
            with self.assertRaises(ValueError):
                predict(events, rows, ids, cfg)

    @unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1", "Requires CUDA and nvcc")
    def test_gpu_matches_strict_snapshots_across_batch_boundary_and_high_degree(self) -> None:
        # The star forces three incoming segments. Queries 126-128 have equal
        # timestamps across the boundary, and the final batch is incomplete.
        rng = np.random.default_rng(1512)
        history = [[0, v, v % 8] for v in range(1, 146)]
        history += [[1, 0, 3], [1, 0, 3], [0, 1, 4], [0, 0, 5], [2, 3, 4]]
        history.sort(key=lambda row: row[2])
        stream = [[i % 5, i % 3, 10 + i//3] for i in range(134)]
        events = np.array(history + stream, dtype=np.int32)
        events[:, 2] *= 86400
        rows = np.arange(len(history), len(events), dtype=np.int64)
        ids = rng.integers(0, 146, size=(len(rows), 21), dtype=np.int32)
        ids[:, :5] = [0, 1, 0, 2, 146]
        ids[:, 5] = events[rows, 0]
        for graph, cfg in CONFIGS.items():
            with self.subTest(graph=graph):
                flow = predict(events, rows, ids, cfg)
                self.assertEqual(flow.dtype, np.float64)
                np.testing.assert_array_equal(flow[:, 0], flow[:, 2])
                np.testing.assert_array_equal(flow[:, 4], 0.)
                for i in (0, 2, 3, 64, 125, 126, 127, 128, 129, 133):
                    expected = reference(events, rows[i], ids[i], cfg)
                    np.testing.assert_allclose(flow[i], expected, rtol=1e-12, atol=1e-30)
                # Same history whether the remaining queries are batched or absent.
                subset = predict(events, rows[:128], ids[:128], cfg)
                np.testing.assert_allclose(subset, flow[:128], rtol=1e-12, atol=1e-30)
