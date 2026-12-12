import math
import unittest

import numpy as np

from round8.audit import check_panel


class MemoryAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        day = 86400
        end = 28 * day + day // 2
        # Just before the shifted day boundary, a one-second-old event belongs to lag 1.
        stream = [(0, 1, end - lag * day) for lag in (28, 21, 14, 7, 6, 3, 2, 1)]
        stream += [(1, 0, end - day), (1, 0, end - day), (0, 2, end - day),
                   (0, 1, end - 1), (2, 0, end - 1), (0, 0, end - 1),
                   (100, 101, end - 1), (0, 1, end), (0, 1, end), (0, 0, end + 1)]
        self.events = np.array(stream, np.int32)
        self.rows = np.array([16, 0, 17, 8, 10])
        self.ids = np.array([[1, 2, 3], [1, 0, 2], [0, 1, 2],
                             [0, 2, 1], [2, 1, 0]], np.int32)
        self.base = np.zeros((*self.ids.shape, 64), np.float16)
        self.x = np.zeros((*self.ids.shape, 128), np.float16)
        self.base[:, :, :32] = self.x[:, :, :32] = np.arange(32)
        self.x[:, :, 112:] = np.arange(16)
        for i, row in enumerate(self.rows):
            u, _, t = stream[row]
            for j, v in enumerate(self.ids[i]):
                for direction, pair in enumerate([(u, v), (v, u)]):
                    dt = [t-s for a, b, s in stream if (a, b) == pair and s < t]
                    lags = [(t+day//2)//day - (t-d+day//2)//day for d in dt]
                    for k, tau in enumerate([300, 7200, day, 3*day, 7*day, 14*day, 30*day, 365*day]):
                        total = sum(math.exp(-d/tau) for d in dt)
                        self.x[i, j, 80 + 8*direction + k] = math.log1p(total)
                    for k, lag in enumerate([1, 2, 3, 6, 7, 14, 21, 28]):
                        self.x[i, j, 96 + 8*direction + k] = math.log1p(lags.count(lag))

    def test_strict_prefix_with_duplicates_ties_and_self_loops(self) -> None:
        for size in (1, 4, 100):
            n, absolute, relative = check_panel(
                self.events, self.rows, self.ids, self.base, self.x, size)
            self.assertEqual(n, len(self.rows))
            self.assertLess(absolute, 1e-3)
            self.assertLess(relative, 5e-4)

    def test_all_pair_features_and_rotating_negative(self) -> None:
        for i, col in [(0, 0), (0, 1), (1, 2)]:
            for feature in range(80, 112):
                x = self.x.copy()
                x[i, col, feature] += 1
                with self.assertRaisesRegex(AssertionError, f"candidate {col}, feature {feature}"):
                    check_panel(self.events, self.rows, self.ids, self.base, x)

    def test_checks_other_candidates_for_copies_and_source_features(self) -> None:
        for feature in (0, 31, 112, 127):
            x = self.x.copy()
            x[0, 2, feature] += 1
            with self.assertRaises(AssertionError):
                check_panel(self.events, self.rows, self.ids, self.base, x)

    def test_sampling_includes_last_row(self) -> None:
        rows, ids, base, x = (np.repeat(a[:1], 257, axis=0)
                              for a in (self.rows, self.ids, self.base, self.x))
        n, _, _ = check_panel(self.events, rows, ids, base, x)
        self.assertEqual(n, 128)
        x[-1, 0, 85] += 1
        with self.assertRaisesRegex(AssertionError, "panel row 256"):
            check_panel(self.events, rows, ids, base, x)
