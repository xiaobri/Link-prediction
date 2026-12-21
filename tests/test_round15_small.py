import unittest

import numpy as np

from round15.small import bounds, candidates
from round15.small_fit import clock, replay, training


class SmallPanelTests(unittest.TestCase):
    def test_split_does_not_cut_ties(self) -> None:
        events = np.ones((40, 3), dtype=np.int32)
        events[:, 2] = np.arange(40) // 3
        a, b = bounds(events)
        self.assertEqual((a, b), (30, 36))
        for k in (a, b):
            self.assertLess(events[k-1, 2], events[k, 2])
        with self.assertRaises(ValueError):
            candidates(events, a+1, b, 1)
        with self.assertRaises(ValueError):
            bounds(events[:3])

    def test_sampler_matches_direct_full_stream_in_both_directions(self) -> None:
        # Includes reverse edges, repeated current positives and a self-loop.
        e = np.array([[4, 1, 0], [4, 2, 0], [3, 4, 0], [4, 5, 1], [5, 6, 1],
                      [1, 2, 2], [1, 2, 2], [3, 1, 2], [4, 4, 2], [4, 5, 3],
                      [5, 6, 3], [1, 6, 4], [4, 3, 5]], dtype=np.int32)
        for seed in (1, 2):
            rng = np.random.RandomState(seed)
            expected = []
            for u, v, t in e[5:]:
                cur = e[e[:, 2] == t]
                known = np.r_[cur[cur[:, 0] == u, 1], cur[cur[:, 1] == u, 0]]
                pool = np.setdiff1d(np.unique(e[:, 1]), known)
                expected.append(np.r_[v, rng.choice(pool, 3, replace=False)])
            rows, ids = candidates(e, 5, len(e), seed, size=5, negatives=3)
            sample = np.sort(np.random.default_rng(1500+seed).choice(len(e)-5, 5, replace=False))
            np.testing.assert_array_equal(rows, sample+5)
            np.testing.assert_array_equal(ids, np.asarray(expected)[sample])
            self.assertEqual(rows.dtype, np.int64)
            self.assertEqual(ids.dtype, np.int32)
            all_rows, all_ids = candidates(e, 5, len(e), seed, negatives=3)
            np.testing.assert_array_equal(all_rows, np.arange(5, len(e)))
            np.testing.assert_array_equal(all_ids, expected)

    def test_training_replacement_excludes_all_simultaneous_positives(self) -> None:
        e = np.zeros((260, 3), np.int32)
        e[:, 0] = 1
        e[:, 1] = np.arange(2, 262)
        e[:, 2] = np.arange(len(e)) // 2
        for size in (50, 500):
            cut, rows, ids = training(e, size=size)
            self.assertEqual(cut, 158)
            self.assertEqual(len(rows), size)
            self.assertTrue(np.all(rows >= cut))
            self.assertEqual(len(np.unique(rows)) < len(rows), size == 500)
            np.testing.assert_array_equal(ids[:, 0], e[rows, 1])
            self.assertFalse(np.any(ids[:, 1:] == e[rows ^ 1, 1:2]))
            self.assertTrue(np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0))

    def test_subsecond_grouping_without_int32_overflow(self) -> None:
        e = np.array([[1, 2, 0], [1, 3, 400], [1, 4, 400], [1, 5, 401],
                      [1, 6, 2_678_390_016]], np.int64)
        features, groups = clock(e, True)
        np.testing.assert_array_equal(features[:, 2], [0, 0, 0, 0, 2678390])
        np.testing.assert_array_equal(groups[:, 2], [0, 1, 1, 2, 3])
        np.testing.assert_array_equal(features[:, 3], groups[:, 2])
        self.assertEqual(groups.dtype, np.int32)
        self.assertTrue(groups.flags.c_contiguous)

    def test_duplicate_rows_replay_one_history(self) -> None:
        e = np.array([[1, 2, 1], [2, 4, 1], [1, 4, 2], [1, 4, 2], [1, 4, 3]], np.int32)
        rows = np.array([2, 2, 3, 4], np.int64)
        ids = np.full((len(rows), 101), 4, np.int32)
        x, raw = replay(e, rows, ids, 2)
        np.testing.assert_array_equal(raw[:2], raw[1:3])
        np.testing.assert_array_equal(x[:2], x[1:3])
        np.testing.assert_array_equal(x[:, 0, 21], [0, 0, 0, 1])
        np.testing.assert_array_equal(x[:, 0, 17], np.log1p([1, 1, 1, 2]).astype(np.float16))
