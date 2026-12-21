import unittest

import numpy as np

from round7.data import compress
from round15.extra_inputs import batches, count_fields, panel_indices, parallel_replay, sample
from round15.validation import replay


class ExtraInputTests(unittest.TestCase):
    def test_sample_uses_original_rows(self) -> None:
        for split, seed in (("val", 1501), ("test", 1307)):
            choices = np.random.default_rng(seed).choice(6200, 4096, replace=False)
            rows = sample(31, 6231, split)
            self.assertEqual(rows.dtype, np.int64)
            np.testing.assert_array_equal(rows, np.sort(choices) + 31)
            self.assertTrue(np.all(np.diff(rows) > 0))

    def test_map_keeps_multiplicity_and_chronological_file_order(self) -> None:
        events = np.array([[1, 3, 1], [2, 3, 2], [1, 3, 2], [2, 3, 2],
                           [1, 2, 2], [1, 2, 3], [1, 3, 3]], dtype=np.int32)
        unique, _ = compress(events, 1, len(events))
        rows = np.arange(1, len(events))
        idx = panel_indices(events, unique, rows)
        np.testing.assert_array_equal(idx, [2, 1, 2, 0, 3, 4])
        np.testing.assert_array_equal(events[unique[idx]], events[rows])
        with self.assertRaises(ValueError):
            panel_indices(events, unique, np.array([0]))

    def test_parallel_replay_matches_first_stage(self) -> None:
        events = np.array([[1, 2, 1], [2, 4, 2], [3, 5, 3], [1, 6, 4],
                           [1, 4, 4], [1, 4, 5], [2, 3, 6]], dtype=np.int32)
        rows = np.array([4, 5], dtype=np.int64)
        ids = np.full((2, 101), 2, dtype=np.int32)
        ids[:, 0] = 4
        expected = replay(events, 3, rows, ids)
        actual = parallel_replay(events, 3, rows, ids)
        for x, y in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_count_fields_both_candidate_widths(self) -> None:
        for width in (21, 101):
            x = np.zeros((1, width, 128), dtype=np.float16)
            x[0, :, 17:19] = [2., 3.]
            raw = np.zeros((1, width, 8, 16), dtype=np.uint8)
            raw[0, 1, :3, 0] = 255
            raw[0, -1, :, 0] = 255
            result = count_fields(x, raw)
            self.assertEqual(result.dtype, np.float32)
            self.assertEqual(result.shape, (1, width, 3))
            np.testing.assert_array_equal(result[..., :2], x[..., 17:19])
            np.testing.assert_array_equal(result[0, [0, 1, -1], 2], [0, .375, 1])

    def test_batches_preserve_full_and_tail_dimensions(self) -> None:
        idx = np.array([7, 3, 4, 2, 2, 9, 8, 9, 1])
        groups = batches(idx, 10, 4)
        all_positions = np.concatenate([pos for pos, _ in groups])
        np.testing.assert_array_equal(np.sort(all_positions), np.arange(len(idx)))
        for pos, size in groups:
            self.assertLessEqual(len(pos), size)
            self.assertTrue(np.all(np.where(idx[pos] < 8, 4, 2) == size))


if __name__ == "__main__":
    unittest.main()
