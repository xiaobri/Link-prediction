import unittest

import numpy as np

from round10.shift import compare


class MatchedTransferTests(unittest.TestCase):
    def test_paired_scores_keep_event_weight_and_seed_count(self) -> None:
        a = np.tile([1., 0.5, 0.25], (3, 1))
        b = a - 0.125
        blocks, counts = np.array([0, 0, 2]), np.array([4, 1, 3])
        first, second, interval = compare(a, b, blocks, counts, 0)
        np.testing.assert_allclose(first, np.repeat(a, counts, axis=1).mean(1))
        np.testing.assert_allclose(second - first, -0.125)
        np.testing.assert_allclose(interval, -0.125)
        with self.assertRaises(ValueError):
            compare(a[:2], b, blocks, counts, 0)
        with self.assertRaises(ValueError):
            compare(a, b*0, blocks, counts, 0)
