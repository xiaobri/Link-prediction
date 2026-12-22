import unittest

import numpy as np

from round15.small import candidates
from round16.small import audit, full_test


class FullPanelTests(unittest.TestCase):
    def setUp(self) -> None:
        # Repeated observations, both directions, a loop and a new destination.
        # The last two timestamps are one millisecond apart and exceed int32.
        prefix = [(1, i % 11 + 1, i) for i in range(34)]
        t = 2_678_390_015
        test = [(1, 2, t), (1, 2, t), (3, 1, t), (1, 4, t), (1, 1, t),
                (1, 14, t+1)]
        self.events = np.array(prefix + test, dtype=np.int64)

    def test_full_test_matches_direct_draws_and_sample(self) -> None:
        rows, ids = full_test(self.events, negatives=5)
        np.testing.assert_array_equal(rows, np.arange(34, 40))
        rng = np.random.RandomState(2)
        for row, values in zip(rows, ids):
            u, v, t = self.events[row]
            now = self.events[self.events[:, 2] == t]
            invalid = np.r_[now[now[:, 0] == u, 1], now[now[:, 1] == u, 0]]
            pool = np.setdiff1d(self.events[:, 1], invalid)
            np.testing.assert_array_equal(values, np.r_[v, rng.choice(pool, 5, replace=False)])
        sample_rows, sample_ids = candidates(self.events, 34, 40, seed=2, size=3, negatives=5)
        np.testing.assert_array_equal(ids[sample_rows - 34], sample_ids)
        audit(self.events, rows, ids, negatives=5)

    def test_audit_rejects_missing_rows_and_illegal_candidates(self) -> None:
        rows, ids = full_test(self.events, negatives=5)
        with self.assertRaises(ValueError):
            audit(self.events, rows[1:], ids[1:], negatives=5)
        # Positive, reverse, simultaneous, loop, catalog gap, outside range, duplicate.
        for bad in (2, 3, 4, 1, 12, 15, -1, ids[0, 2]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                altered = ids.copy()
                altered[0, 1] = bad
                audit(self.events, rows, altered, negatives=5)
