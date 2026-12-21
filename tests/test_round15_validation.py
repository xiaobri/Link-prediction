import importlib.util
import unittest

import numpy as np

from round15.validation import candidates, replay, verify

HAS_SEQ = importlib.util.find_spec("tgb_seq") is not None


class ValidationTests(unittest.TestCase):
    @unittest.skipUnless(HAS_SEQ, "requires the pinned TGB-Seq sampler")
    def test_official_draws_precede_sampling(self) -> None:
        # A deliberately small range exercises rejection and duplicate negatives.
        events = np.array([[8, 1, 0], [8, 101, 1]] +
                          [[9, 2 + i, 2 + i] for i in range(25)], dtype=np.int32)
        state = np.random.get_state()
        rows, ids = candidates("Flickr", events, 2, size=11)
        for actual, prior in zip(np.random.get_state(), state):
            np.testing.assert_array_equal(actual, prior)
        self.assertEqual(rows.dtype, np.int64)
        self.assertEqual(ids.dtype, np.int32)
        select = np.sort(np.random.default_rng(1501).choice(25, 11, replace=False))
        np.testing.assert_array_equal(rows, select + 2)
        rng = np.random.RandomState(0)
        full = rng.randint(1, 101, size=(25, 100))
        while True:
            rejected = np.nonzero(full == events[2:, 1:2])[0]
            if not len(rejected):
                break
            full[rejected] = rng.randint(1, 101, size=(len(rejected), 100))
        np.testing.assert_array_equal(ids[:, 0], events[rows, 1])
        np.testing.assert_array_equal(ids[:, 1:], full[select])
        self.assertTrue((np.diff(np.sort(ids[:, 1:]), axis=1) == 0).any())

    def test_replay_uses_unsampled_events_only_after_their_time(self) -> None:
        events = np.array([[1, 2, 1], [2, 4, 2], [3, 5, 3], [1, 6, 4],
                           [1, 4, 4], [1, 4, 5], [2, 3, 6]], dtype=np.int32)
        rows = np.array([4, 5], dtype=np.int64)
        ids = np.full((2, 101), 2, dtype=np.int32)
        ids[:, 0] = 4
        x, paths = replay(events, 3, rows, ids)
        self.assertEqual((x.shape, x.dtype), ((2, 101, 128), np.float16))
        self.assertEqual((paths.shape, paths.dtype), ((2, 101, 8, 16), np.uint8))
        self.assertEqual(paths[0, 0, 0, 0], 255)
        events[3, 1] = 2
        other_x, other_paths = replay(events, 3, rows, ids)
        for original, changed in ((x, other_x), (paths, other_paths)):
            np.testing.assert_array_equal(original[0], changed[0])
            self.assertFalse(np.array_equal(original[1], changed[1]))
        events[-1, 1] = 2
        later_x, later_paths = replay(events, 3, rows, ids)
        np.testing.assert_array_equal(other_x, later_x)
        np.testing.assert_array_equal(other_paths, later_paths)

    @unittest.skipUnless(HAS_SEQ, "requires the pinned TGB-Seq evaluator")
    def test_verify_checks_each_midrank(self) -> None:
        scores = np.zeros((2, 101), dtype=np.float32)
        scores[0, :4] = [1, 2, 1, 1]
        expected = np.array([1/3, 1/51], dtype=np.float64)
        verify(scores, expected)
        with self.assertRaises(AssertionError):
            verify(scores, expected[::-1])
        scores[1, -1] = np.nan
        with self.assertRaises(ValueError):
            verify(scores, expected)


if __name__ == "__main__":
    unittest.main()
