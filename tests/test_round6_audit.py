import unittest

import numpy as np

from round5.history import History
from round6.audit import check_candidates, check_features


class PanelAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.e = np.array([[0, 2, 0], [1, 2, 1], [0, 3, 2], [0, 4, 2],
                           [0, 4, 2], [1, 4, 2], [0, 2, 3], [0, 3, 4]], np.int32)
        self.rows = np.array([2, 3, 4, 6, 7])
        self.ids = np.array([[3, 2, -1], [4, 2, -1], [4, 2, -1],
                             [2, 4, 3], [3, 2, 4]], np.int32)

    def test_replay_skips_all_current_rows_and_checks_both_candidates(self) -> None:
        neg = check_candidates(self.e, self.rows, self.ids, None)
        x = np.empty((*self.ids.shape, 88), np.float32)
        for i, r in enumerate(self.rows):
            u, _, t = self.e[r]
            history = History(2, 3)
            prefix = self.e[self.e[:, 2] < t]
            prefix[:, 1] -= 2
            history.update(prefix)
            local = np.maximum(self.ids[i:i + 1] - 2, 0)
            history.score(np.array([u], np.int32), local, int(t), x[i:i + 1])
        x = x.astype(np.float16)
        check_features(self.e, self.rows, self.ids, neg, x)
        for col, feature in [(0, 0), (neg[1], 27)]:
            wrong = x.copy()
            wrong[1, col, feature] += 1
            with self.assertRaises(AssertionError):
                check_features(self.e, self.rows, self.ids, neg, wrong)

    def test_training_masks_use_unsampled_rows_and_filtered_pool_size(self) -> None:
        rows = np.array([2, 6])
        ids = np.array([[3, 4, 2], [2, 4, 3]], np.int32)
        w = np.array([[0, -np.inf, 0], [0, 0, 0]], np.float32)
        neg = check_candidates(self.e, rows, ids, w)
        self.assertEqual(neg[0], 2)
        with self.assertRaises(ValueError):
            check_candidates(self.e, rows, ids, np.zeros_like(w))
        w[0, 2] = np.log(2)
        with self.assertRaises(AssertionError):
            check_candidates(self.e, rows, ids, w)

    def test_bad_evaluation_lists(self) -> None:
        for bad in ([3, 4, -1], [3, -1, 2], [3, 2, 2], [3, 2, 5]):
            ids = self.ids.copy()
            ids[0] = bad
            with self.assertRaises(ValueError):
                check_candidates(self.e, self.rows, ids, None)
