import unittest

import numpy as np

from round7.audit import check_panel


class PrefixAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.e = np.array([[0, 1, 0], [0, 1, 0], [1, 0, 0], [2, 2, 4],
                           [0, 1, 4], [0, 1, 4], [1, 0, 7], [0, 0, 8]], np.int32)
        # Include an out-of-order panel, a duplicate row, tied positives and a self-loop.
        self.rows = np.array([7, 3, 5, 1, 5, 6])
        self.ids = np.array([[0, 1, 3], [2, 0, 1], [1, 0, 3],
                             [1, 0, 3], [1, 3, 2], [0, 3, 1]], np.int32)
        self.x = np.zeros((*self.ids.shape, 64), np.float16)
        for i, row in enumerate(self.rows):
            u, _, t = self.e[row]
            a, b, time = self.e[self.e[:, 2] < t].T
            for j, v in enumerate(self.ids[i]):
                direct = time[(a == u) & (b == v)]
                reverse = time[(a == v) & (b == u)]
                self.x[i, j, :8] = np.log1p([(a == u).sum(), (b == u).sum(),
                                              (a == v).sum(), (b == v).sum(),
                                              len(direct), len(reverse),
                                              t-direct[-1] if len(direct) else 0,
                                              t-reverse[-1] if len(reverse) else 0])
                self.x[i, j, 8] = u == v

    def test_chunked_strict_prefix(self) -> None:
        for size in (1, 3, 100):
            self.assertEqual(check_panel(self.e, self.rows, self.ids, self.x, size), len(self.rows))

    def test_detects_wrong_history_on_both_candidates(self) -> None:
        for col in (0, 1):
            for feature in range(9):
                wrong = self.x.copy()
                wrong[2, col, feature] += 1
                with self.assertRaisesRegex(AssertionError, f"candidate {col}, feature {feature}"):
                    check_panel(self.e, self.rows, self.ids, wrong)

    def test_wrong_positive_or_collision(self) -> None:
        for col in (0, 1):
            wrong = self.ids.copy()
            wrong[0, col] = 1 - col
            with self.assertRaises(ValueError):
                check_panel(self.e, self.rows, wrong, self.x)

    def test_sampling_includes_last_row(self) -> None:
        rows = np.repeat(self.rows[:1], 3000)
        ids = np.repeat(self.ids[:1], len(rows), axis=0)
        x = np.repeat(self.x[:1], len(rows), axis=0)
        self.assertEqual(check_panel(self.e, rows, ids, x), 2048)
        x[-1, 0, 8] = 0
        with self.assertRaisesRegex(AssertionError, "panel row 2999"):
            check_panel(self.e, rows, ids, x)
