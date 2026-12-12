import unittest

import numpy as np

from round5.history import History
from round6.data import check_catalog
from round6.patterns import Patterns
from round6.prepare import exclude_simultaneous, groups


class TransferTests(unittest.TestCase):
    def test_base_matches_frozen_columns(self) -> None:
        h = History(4, 7)
        h.update(np.array([[0, 3, 4], [0, 4, 5], [1, 4, 6]], np.int32))
        y = np.empty((1, 7, 128), np.float32)
        x = np.empty((1, 7, 88), np.float32)
        ids = np.arange(7, dtype=np.int32)[None, :]
        for out in (x, y):
            h.score(np.array([0], np.int32), ids, 9, out)
        np.testing.assert_array_equal(x, y[:, :, :88])

    def test_chunk_boundary_excludes_whole_second(self) -> None:
        e = np.array([[0, 3, 0], [1, 4, 1], [0, 3, 1], [0, 2, 1], [0, 2, 2]])
        self.assertEqual(list(groups(e, np.array([2, 3, 4]))), [(0, 2, 1, 4), (2, 3, 4, 5)])

    def test_mask_simultaneous_in_fixed_and_random(self) -> None:
        ids = np.array([2, 4, 1, 5, 6])
        w = np.log([1., 1., 1., 3., 3.])
        exclude_simultaneous(ids, w, 9, {4, 5, 8})
        np.testing.assert_allclose(np.exp(w), [1, 0, 1, 0, 4])

    def test_catalog_preserves_duplicate_queries(self) -> None:
        e = np.array([[0, 2, 1], [0, 2, 1], [0, 3, 1], [0, 4, 2]])
        ids = np.array([[2, 4, -1], [2, 4, -1], [3, 4, -1], [4, 2, 3]])
        check_catalog(e, ids, 2, 3)
        ids[0, 1] = 3
        with self.assertRaises(ValueError):
            check_catalog(e, ids, 2, 3)


class PatternTests(unittest.TestCase):
    def setUp(self) -> None:
        self.s = Patterns(3, 6)

    def score(self, time: int, order: tuple = (0, 1, 2, 3)) -> np.ndarray:
        x = np.full((1, len(order), 40), np.nan, np.float32)
        self.s.score(np.array([0], np.int32), np.array([order], np.int32), time, x)
        self.assertTrue(np.isfinite(x).all())
        return x[0]

    def test_match_tolerance_order_and_personal_history(self) -> None:
        self.s.update(np.array([[0, 0, 1], [0, 1, 5], [0, 2, 15],
                                [1, 1, 17], [1, 2, 29], [0, 0, 31], [0, 1, 35]], np.int32))
        f = self.score(45)
        np.testing.assert_allclose(f[2, :9], np.log1p([2, 1, 2, 2, 1, 0, 1, 0, 1]))
        np.testing.assert_allclose(f[2, 16:20], np.log1p([1, 1, 1, 1]))
        self.assertEqual(f[2, 15], 1)
        np.testing.assert_equal(f[::-1], self.score(45, (3, 2, 1, 0)))
        self.assertEqual(self.score(50)[2, 2], 0)

    def test_equal_timestamp_no_transition_or_early_access(self) -> None:
        self.s.update(np.array([[1, 0, 1], [1, 1, 3], [1, 2, 3], [0, 1, 4]], np.int32))
        with self.assertRaises(ValueError):
            self.score(4)
        self.assertEqual(self.score(6)[2, 0], 0)
        self.s.update(np.array([[0, 0, 7]], np.int32))
        np.testing.assert_allclose(self.score(9)[[1, 2], 1], np.log(2))
