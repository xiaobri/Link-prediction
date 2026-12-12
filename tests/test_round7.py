import unittest

import numpy as np

from round7 import sparse
from round7.data import check_ids, compress


def features(rows: list, task: int, query: int, ids: list, cut: int = 1) -> np.ndarray:
    e = np.array(rows, np.int32)
    out = np.full((1, len(ids), 64), np.nan, np.float16)
    sparse.replay(e, np.ones(len(e), np.float32), np.array([query], np.int64),
                  cut, 12, task, np.array([ids], np.int32), out.view(np.uint16))
    if not np.isfinite(out).all():
        raise AssertionError("Incomplete feature row")
    return out[0].astype(np.float32)


class SparseTests(unittest.TestCase):
    def test_current_second_and_future_not_visible(self) -> None:
        prefix = [[1, 5, 0], [2, 1, 10], [3, 4, 20]]
        a = prefix + [[0, 2, 21], [0, 5, 21], [1, 2, 27]]
        b = prefix + [[3, 5, 21], [0, 2, 21], [5, 1, 28]]
        for mode in range(3):
            f = features(a, mode, 4, [5, 2])
            np.testing.assert_array_equal(f, features(b, mode, 4, [2, 5])[::-1])
            self.assertEqual(f[0, 0], 0)

    def test_review_common_prior_items(self) -> None:
        data = [[1, 5, 1], [1, 6, 3], [2, 5, 4], [2, 6, 5]]
        f = features(data, 0, 3, [6, 7])
        np.testing.assert_allclose(f[:, 48], [np.log(2), 0], rtol=.001)

    def test_directed_coin_path(self) -> None:
        f = features([[0, 1, 5], [1, 2, 10], [2, 0, 11], [0, 2, 13]], 1, 3, [2])
        np.testing.assert_allclose(f[0, [4, 5, 48, 49]], [0, np.log(2), np.log(2), 0], rtol=.001)

    def test_calendar_with_one_hour_shift(self) -> None:
        start = 1546318800
        data = [[0, 1, start], [0, 1, start], [1, 0, start+6*86400],
                [0, 1, start+7*86400-3600]]
        f = features(data, 2, 3, [1], 2)
        np.testing.assert_allclose(f[0, [52, 56, 23]], np.log([3, 2, 3]), rtol=.001)

    def test_training_sampler_masks_entire_second(self) -> None:
        e = np.array([[1, k, k] for k in range(10)] + [[1, 0, 41], [1, 10, 41]], np.int32)
        y = np.empty((1, 9), np.int32)
        sparse.sample(e, np.array([10], np.int64), 10, 30, 0, 29, y)
        self.assertEqual(y[0, 0], 0)
        self.assertEqual(len(np.unique(y)), 9)
        self.assertNotIn(10, y)
        self.assertEqual((y[0, 1:] < 10).sum(), 4)


class CatalogTests(unittest.TestCase):
    def test_multiplicity_and_filtering(self) -> None:
        e = np.array([[2, 4, 3], [0, 4, 3], [0, 3, 3], [0, 3, 3], [2, 4, 4]])
        rows, mult = compress(e, 0, len(e))
        np.testing.assert_equal(mult, [2, 1, 1, 1])
        ids = np.array([[3, 0, 1], [4, 0, 1], [4, 0, 1], [4, 0, 1]])
        check_ids(e[rows], ids, 5)
        ids[0, 1] = 4
        with self.assertRaises(ValueError):
            check_ids(e[rows], ids, 5)

    def test_official_weighted_midrank(self) -> None:
        try:
            import tgb.linkproppred.evaluate  # noqa: F401
        except ImportError:
            self.skipTest("Requires the TGB checkout")
        from round7.run import metrics
        rr = metrics("flight", np.array([[.4, .4, .1], [.3, .4, .8]]), np.array([3, 1]))
        self.assertAlmostEqual(np.average(rr, weights=[3, 1]), 7/12)
