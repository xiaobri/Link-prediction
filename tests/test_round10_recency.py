import unittest

import numpy as np

from round7.run import metrics
from round10._recency import latest


class RecencyTests(unittest.TestCase):
    def test_second_resolution_and_simultaneous_queries(self) -> None:
        t = 1_600_000_000
        events = np.array([[0, 1, 0], [2, 0, 5], [0, 3, t], [0, 1, t + 1],
                           [0, 2, t + 2], [0, 3, t + 2], [0, 2, t + 3]], np.int32)
        rows = np.array([0, 2, 5, 4, 6], np.int64)
        ids = np.array([[1, 2, 3], [3, 1, 2], [3, 2, 1], [2, 1, 3], [2, 3, 1]], np.int32)
        actual = latest(events, rows, ids)
        self.assertEqual(actual.dtype, np.int32)
        np.testing.assert_array_equal(actual, [
            [-1, -1, -1], [-1, 0, -1], [t, -1, t + 1], [-1, t + 1, t],
            [t + 2, t + 2, t + 1]])

    def test_full_history_matches_direct_search(self) -> None:
        rng = np.random.default_rng(111)
        events = rng.integers(0, 7, (200, 3), dtype=np.int32)
        events[:, 2] = np.arange(len(events)) // 8
        rows = np.arange(3, len(events), 3, dtype=np.int64)
        ids = rng.integers(0, 8, (len(rows), 5), dtype=np.int32)
        expected = np.empty_like(ids)
        for i, (u, _, t) in enumerate(events[rows]):
            history = events[(events[:, 0] == u) & (events[:, 2] < t)]
            for j, dest in enumerate(ids[i]):
                expected[i, j] = history[history[:, 1] == dest, 2].max(initial=-1)
        np.testing.assert_array_equal(latest(events, rows, ids), expected)

    def test_unsorted_queries_and_events_are_rejected(self) -> None:
        events = np.array([[0, 1, 0], [0, 2, 1]], np.int32)
        ids = np.array([[1], [2]], np.int32)
        with self.assertRaises(ValueError):
            latest(events, np.array([1, 0], np.int64), ids)
        with self.assertRaises(ValueError):
            latest(events[::-1].copy(), np.array([0, 1], np.int64), ids)
        with self.assertRaises(ValueError):
            latest(events, np.array([0, 2], np.int64), ids)

    def test_official_midrank_for_missing_and_tied_history(self) -> None:
        try:
            import tgb.linkproppred.evaluate  # noqa: F401
        except ImportError:
            self.skipTest("Official TGB evaluator unavailable")
        t = 1_600_000_000
        scores = np.array([[-1, -1, -1], [t, t, t + 1], [t + 1, t, -1]], np.int32)
        rr = metrics("flight", scores, np.array([4, 2, 1]))
        np.testing.assert_allclose(rr, [.5, .4, 1.])
