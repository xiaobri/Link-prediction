import unittest

import numpy as np

from round11.prepare import official_candidates
from round13.data import (audit_candidates, check_mixture, copy_columns, domain,
                          history_flags, simultaneous, training_rows)


class NewGraphTests(unittest.TestCase):
    def test_global_ids_preserved_and_checked(self) -> None:
        e = np.array([[3, 1, 1], [4, 2, 1], [3, 2, 2]], np.int32)
        self.assertEqual(domain(e, 2, True)["train_dst_range"], [1, 2])
        e[2, 0] = 2
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            domain(e, 2, True)
        self.assertEqual(domain(e, 2, False)["nodes"], 4)
        e[2, 0] = 5
        with self.assertRaisesRegex(ValueError, "unseen"):
            domain(e, 2, False)

    def test_prefix_cut_excludes_complete_timestamp(self) -> None:
        e = np.array([[4, 1, t] for t in (1, 2, 3, 4, 5, 6, 6, 6, 7, 8, 9)], np.int32)
        cut, rows = training_rows(e, 10, 2)
        self.assertEqual(cut, 8)
        np.testing.assert_array_equal(rows, [8, 9])

    def test_same_source_simultaneous_positives_include_unqueried_events(self) -> None:
        e = np.array([[9, 2, 1], [9, 3, 1], [8, 3, 1], [9, 1, 2]], np.int32)
        rows = np.array([1, 2, 3])
        ids = np.array([[3, 2], [3, 2], [1, 2]], np.int32)
        self.assertEqual(simultaneous(e, rows, ids), 1)
        ids[0, 1] = 1
        self.assertEqual(simultaneous(e, rows, ids), 0)

    def test_training_excludes_other_positives_but_keeps_test_lists(self) -> None:
        e = np.array([[200, 1, min(i, 6)] for i in range(8)] +
                     [[200, 102, 8], [200, 101, 8]], np.int32)
        _, rows = training_rows(e, 10, 2)
        ids = np.column_stack((e[rows, 1], np.tile(np.arange(1, 101), (2, 1)))).astype(np.int32)
        audit_candidates(e, rows, ids, 10, 10)
        ids[0, 1] = 101
        with self.assertRaisesRegex(ValueError, "simultaneous"):
            audit_candidates(e, rows, ids, 10, 10)
        ids[0, 2] = 101
        neg = ids[:, 1:].copy()
        panel = official_candidates(e, 8, neg)
        counts = audit_candidates(e, rows, panel, 6, 8, neg)
        self.assertEqual(counts["simultaneous_lists"], 1)
        self.assertEqual(counts["repeated_lists"], 1)
        with self.assertRaisesRegex(ValueError, "Modified"):
            audit_candidates(e, rows, panel, 6, 8, neg[:, ::-1])

    def test_fixed_history_pool_skips_same_timestamp_outside_sample(self) -> None:
        e = np.array([[4, 2, 1], [4, 3, 1], [4, 1, 2], [4, 3, 2]], np.int32)
        ids = np.array([[1, 2, 7]], np.int32)
        rows = np.array([2], np.int64)
        self.assertEqual(check_mixture(e, rows, ids, 2), 1)
        with self.assertRaisesRegex(ValueError, "neighbor pool"):
            check_mixture(e, rows, ids[:, [0, 2, 1]], 2)

    def test_join_uses_exactly_32_fields_from_original(self) -> None:
        old = np.full((2, 3, 64), 1, np.float16)
        x = np.full((2, 3, 128), 2, np.float16)
        copy_columns(old, x)
        np.testing.assert_array_equal(x[:, :, :32], 1)
        np.testing.assert_array_equal(x[:, :, 32:], 2)

    def test_same_time_reversal_does_not_enter_history(self) -> None:
        e = np.array([[1, 2, 1], [2, 1, 1], [2, 1, 2]], np.int32)
        x = np.zeros((3, 1, 128), np.float16)
        x[2, 0, 21:23] = 1
        self.assertEqual(history_flags(e, np.arange(3), x), 1)
        x[1, 0, 22] = 1
        with self.assertRaises(AssertionError):
            history_flags(e, np.arange(3), x)


if __name__ == "__main__":
    unittest.main()
