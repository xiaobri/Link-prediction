import unittest

import numpy as np

from round5.data import boundaries
from round5.history import History, WIDTH
from round5.prepare import buckets


class HistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = History(4, 200)

    def update(self, rows: list[list[int]]) -> None:
        self.state.update(np.array(rows, np.int32))

    def features(self, t: int, ids: tuple = (1, 2, 3)) -> np.ndarray:
        x = np.full((1, len(ids), WIDTH), np.nan, np.float32)
        self.state.score(np.array([0], np.int32), np.array([ids], np.int32), t, x)
        self.assertTrue(np.isfinite(x).all())
        return x[0]

    def test_quantile_boundaries_and_buckets(self) -> None:
        t = np.array([0, 1, 2, 3, 4, 4, 4, 7, 7, 9])
        self.assertEqual(boundaries(t), (7, 9))
        self.assertEqual(list(buckets(t))[-3:], [(4, 7), (7, 9), (9, 10)])
        with self.assertRaises(ValueError):
            boundaries(t[::-1])

    def test_intervening_editor_and_reset(self) -> None:
        self.update([[0, 1, 2], [0, 2, 3], [1, 1, 4], [1, 1, 5], [2, 1, 5]])
        f = self.features(6)
        np.testing.assert_array_equal(f[:, 48], [1, 0, 0])
        np.testing.assert_allclose(f[:, 49], [np.log(4), 0, 0])
        np.testing.assert_array_equal(f[:, 27], [0, 1, 0])
        np.testing.assert_array_equal(f[:, 26], [1, 1, 0])
        self.update([[0, 1, 6]])
        self.assertEqual(self.features(7)[0, 48], 0)

    def test_tied_events_and_candidate_order(self) -> None:
        self.update([[0, 2, 1], [0, 1, 3], [0, 3, 3]])
        with self.assertRaises(ValueError):
            self.features(3)
        with self.assertRaises(ValueError):
            self.features(2)
        f = self.features(4)
        np.testing.assert_array_equal(f[::-1], self.features(4, (3, 2, 1)))
        self.assertEqual(f[0, 40], 0)  # no 1 -> 3 transition within a tie
        self.assertGreater(f[1, 40], 0)

    def test_stratified_sample(self) -> None:
        self.update([[0, 1, 1], [3, 4, 2]])
        ids = np.empty((1, 160), np.int32)
        weights = np.empty_like(ids, dtype=np.float32)
        self.state.sample(np.array([[0, 5, 3]], np.int32), ids, weights)
        self.assertEqual(len(np.unique(ids)), 160)
        self.assertEqual(ids[0, 0], 5)
        np.testing.assert_equal(sorted(ids[0, 1:3]), [1, 4])
        np.testing.assert_allclose(np.exp(weights).sum(), 200, rtol=1.e-6)

    def test_latency_only_after_observed_response(self) -> None:
        self.update([[0, 1, 1], [2, 1, 3], [1, 1, 5]])
        f = self.features(10)
        np.testing.assert_allclose(f[0, [88, 94, 103, 104]], [0, 0, np.log(8), np.log(3)])
        self.update([[0, 1, 10], [1, 2, 11]])
        f = self.features(12)
        np.testing.assert_allclose(f[0, [88, 94, 98, 103]], [np.log(2), np.log(2), np.log(6), 0])
        np.testing.assert_allclose(f[1, 114], np.log(2))

    def test_official_ties_and_padding(self) -> None:
        try:
            from tgb.linkproppred.evaluate import Evaluator  # noqa: F401
        except ImportError:
            self.skipTest("Requires optional TGB checkout")
        from round5.run import official_metric
        scores = np.array([[1., 1., 0.], [1., 2., 10.]])
        ids = np.array([[1, 2, 3], [1, 3, -1]])
        np.testing.assert_allclose(official_metric(scores, ids), [2 / 3, .5])

    def test_invalid_ids(self) -> None:
        with self.assertRaises(ValueError):
            self.features(5, (-1, 1))
        with self.assertRaises(ValueError):
            self.update([[1, 200, 1]])
