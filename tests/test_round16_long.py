"""Tests for complete-panel grouped propagation on review and coin."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from round13.ppr import Config
from round15.audit import reference
from round16.long import CONFIGS, batch_cutoffs, grouped, groups, separate_roles


class LongFlowTests(unittest.TestCase):
    def test_batch_cutoffs_count_original_events_before_duplicate_collapse(self) -> None:
        stamps = np.array([0, 1, 2, 3, 3, 3, 4, 4, 5, 5, 6], np.int32)
        rows = np.array([2, 5, 3, 6, 9, 10], np.int64)
        # First batch ends at all the 3's, second at all the 5's.
        np.testing.assert_array_equal(batch_cutoffs(stamps, 2, rows, 3), [2, 2, 2, 4, 4, 6])
        for first, size in [(4, 1), (2, 0), (0, 1), (3, 3)]:
            with self.assertRaises(ValueError):
                batch_cutoffs(stamps, first, rows, size)

    def test_same_source_reuses_only_the_same_snapshot(self) -> None:
        cut = np.array([8, 8, 9, 10, 8, 9])
        src = np.array([1, 3, 1, 3, 1, 1])
        order, bounds = groups(cut, src)
        np.testing.assert_array_equal(order, [0, 4, 1, 2, 5, 3])
        np.testing.assert_array_equal(bounds, [0, 2, 3, 5, 6])

    def test_separate_roles_moves_destinations_including_numeric_self_loops(self) -> None:
        events = np.array([[1, 1, 0], [2, 1, 0], [3, 0, 2]], np.int32)
        ids = np.array([[0, 1, 2, 2]], np.int32)
        history, panel, split = separate_roles(events, ids)
        self.assertEqual(split, 4)
        np.testing.assert_array_equal(history, [[1, 5, 0], [2, 5, 0], [3, 4, 2]])
        np.testing.assert_array_equal(panel, [[4, 5, 6, 6]])
        np.testing.assert_array_equal(events[:, 1], [1, 1, 0])
        np.testing.assert_array_equal(ids, [[0, 1, 2, 2]])
        with self.assertRaises(ValueError):
            grouped(history, np.array([2]), panel, CONFIGS["coin"], np.array([2]),
                    [0], 1, np.empty((1, 4, 3)), split=split)

    def test_no_active_pairs_preserves_restart_and_rejects_future_cut(self) -> None:
        events = np.array([[0, 0, 1], [0, 2, 3], [1, 2, 4]], np.int32)
        rows = np.array([1, 2], np.int64)
        ids = np.array([[2, 0, 0], [2, 1, 3]], np.int32)
        out = np.empty((*ids.shape, 3))
        cut = np.array([3, 3], np.int32)
        grouped(events, rows, ids, CONFIGS["coin"], cut, [0], 1024, out)
        np.testing.assert_array_equal(out[..., 0], [[0., .9, .9], [0., .9, 0.]])
        np.testing.assert_array_equal(out[..., 1:], 0.)
        with self.assertRaises(ValueError):
            grouped(events, rows, ids, CONFIGS["coin"], cut+1, [0], 1024, out)

    @unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1", "Requires CUDA and nvcc")
    def test_grouped_flow_matches_independent_snapshot_with_shards_and_ties(self) -> None:
        rng = np.random.default_rng(16)
        events = rng.integers(0, 33, (896, 3), dtype=np.int32)
        events[:, 2] = 86400 * (np.arange(len(events)) // 4)
        rows = np.arange(120, len(events), dtype=np.int64)
        # Deliberately unsorted indices, varied number of lists per snapshot.
        rng.shuffle(rows)
        ids = rng.integers(0, 37, (len(rows), 21), dtype=np.int32)
        ids[:, 0] = events[rows, 1]
        ids[:, 1] = events[rows, 0]
        ids[:, 2] = ids[:, 0]
        out = np.empty((*ids.shape, 3))
        strict = events[rows, 2]
        batch = batch_cutoffs(events[:, 2], 120, rows, 17)
        for cfg, cut in ((CONFIGS["review"], strict), (CONFIGS["coin"], batch),
                         (Config(90, .5, 1, "sum"), strict),
                         (Config(90, .5, 2, "sum"), batch)):
            with self.subTest(cfg=cfg), tempfile.TemporaryDirectory() as tmp:
                grouped(events, rows, ids, cfg, cut, [0], 139, out, Path(tmp))
                np.testing.assert_array_equal(out[:, 0], out[:, 2])
                replay = np.empty_like(out)
                grouped(events, rows, ids, cfg, cut, [0], 139, replay, Path(tmp))
                np.testing.assert_array_equal(replay, out)
                for i in (0, 1, 20, 140, 310, 652, len(rows)-1):
                    prior = events[events[:, 2] < cut[i]]
                    query = events[rows[i]].copy()
                    query[2] = cut[i]
                    expected = reference(np.vstack((prior, query)), len(prior), ids[i], cfg)
                    np.testing.assert_allclose(out[i], expected, rtol=1e-12, atol=1e-32)
        # The two roles overlap in the raw identifiers. Once separated, a
        # zero-restart odd-length walk alternates between the two partitions.
        history, panel, split = separate_roles(events, ids)
        expected = np.empty_like(out)
        grouped(history, rows, panel, CONFIGS["review"], strict, [0], 139, expected)
        grouped(history, rows, panel, CONFIGS["review"], strict, [0], 139, out, split=split)
        np.testing.assert_array_equal(out, expected)
