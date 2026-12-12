"""Tests for wider history extraction and backward-compatible four-slot records."""
import unittest

import numpy as np

from round9.paths import replay
from round10.audit import check_panel, check_prefix
from round10.prepare import LIMIT


class WideRecordsTests(unittest.TestCase):
    def setUp(self) -> None:
        # Node 1 has fallen out of the 16-target window. Nodes 16 and 14 lack support.
        history = [[0, i, i] for i in range(1, 18)]
        history += [[i, 30, 20] for i in (1, 2, 4, 6, 7, 8, 10, 12, 13, 15, 17)]
        history += [[1, 31, 20], [2, 31, 20]]
        # Tie at the first query. Its source has never visited 32 at query time.
        self.rows = np.array([len(history) + 1, len(history) + 2], dtype=np.int64)
        history += [[3, 32, 21], [0, 30, 21], [0, 32, 22]]
        self.events = np.array(history, dtype=np.int32)
        self.ids = np.array([[30, 32, 31], [32, 31, 30]], dtype=np.int32)

    def panel(self, k: int) -> np.ndarray:
        out = np.full((*self.ids.shape, k, 16), 173, dtype=np.uint8)
        replay(self.events, self.rows, 33, self.ids, out, limit=k)
        return out

    def test_rank_gaps_cutoff_padding_and_timestamp(self) -> None:
        wide = self.panel(LIMIT)
        x = wide[0, 0]
        np.testing.assert_array_equal(x[:, 0], 255)
        ranks = [1, 3, 5, 6, 8, 10, 11, 12]
        np.testing.assert_array_equal(x[:, 1], np.floor(12 * np.log1p(ranks) + .5))
        np.testing.assert_array_equal(wide[0, 2, 1:], 0)
        self.assertEqual(wide[0, 2, 0, 1], round(12 * np.log1p(16)))
        np.testing.assert_array_equal(wide[0, 1], 0)
        self.assertEqual(wide[1, 0, 0, 0], 255)
        n, valid, extra = check_panel(self.events, self.rows, self.ids, wide)
        self.assertEqual((n, valid, extra), (2, 17, 8))

    def test_supported_limits_and_default_prefix(self) -> None:
        previous = np.empty((*self.ids.shape, 4, 16), dtype=np.uint8)
        replay(self.events, self.rows, 33, self.ids, previous)
        longest = self.panel(16)
        self.assertEqual(check_prefix(self.panel(LIMIT), previous), (2, 1))
        for k in (1, 4, LIMIT, 12):
            with self.subTest(k=k):
                np.testing.assert_array_equal(self.panel(k), longest[:, :, :k])

    def test_reject_inconsistent_limits(self) -> None:
        out = self.panel(LIMIT)
        for k in (0, 17):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.panel(k)
        with self.assertRaises(ValueError):
            replay(self.events, self.rows, 33, self.ids, out)

    def test_audits_detect_prefix_and_extra_record_corruption(self) -> None:
        wide = self.panel(LIMIT)
        wide[0, 0, 3, 7] ^= 1
        with self.assertRaises(AssertionError):
            check_prefix(wide, self.panel(4))
        wide[0, 0, 3, 7] ^= 1
        wide[0, 0, 7, 10] ^= 1
        with self.assertRaises(AssertionError):
            check_panel(self.events, self.rows, self.ids, wide)
