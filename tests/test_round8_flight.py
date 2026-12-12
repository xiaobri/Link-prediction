import unittest

import numpy as np

from round8.flight import novelty


class FirstFlightTests(unittest.TestCase):
    def test_first_bucket_duplicates_reverse_and_known_nodes(self) -> None:
        events = np.array([[0, 1, 10], [2, 3, 10], [1, 0, 11], [1, 0, 11], [1, 3, 11],
                           [3, 1, 11], [0, 1, 12], [3, 4, 12]], dtype=np.int32)
        first, reverse, known = novelty(events, np.arange(2, 8))
        np.testing.assert_array_equal(first, [1, 1, 1, 1, 0, 1])
        np.testing.assert_array_equal(reverse, [1, 1, 0, 0, 1, 0])
        np.testing.assert_array_equal(known, [1, 1, 1, 1, 1, 0])


if __name__ == "__main__":
    unittest.main()
