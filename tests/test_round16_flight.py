import unittest

import numpy as np

from round15.extra_audit import flight_one_hop
from round15.flow import predict as original
from round16.flight import CONFIG, predict


class FlightTests(unittest.TestCase):
    def test_same_timestamp_and_restart(self) -> None:
        events = np.array([[0, 0, 0], [0, 1, 0], [2, 0, 0], [0, 1, 1],
                           [0, 2, 1], [0, 2, 1], [0, 3, 2]], dtype=np.int32)
        rows = np.array([0, 5, 3, 6], np.int64)
        ids = np.tile(np.array([0, 1, 2, 3, 2], np.int32), (len(rows), 1))
        result = predict(events, rows, ids, threads=2)
        np.testing.assert_array_equal(result[0, :, 0], [.2, 0., 0., 0., 0.])
        np.testing.assert_array_equal(result[1, :, 0], [.2, .4, .4, 0., .4])
        np.testing.assert_array_equal(result[1], result[2])
        self.assertGreater(result[3, 2, 0], result[3, 1, 0])
        for i, row in enumerate(rows):
            np.testing.assert_allclose(result[i], flight_one_hop(events, row, ids[i]),
                                       rtol=1e-14, atol=0.)

    def test_exact_original_flow_including_parallel_events_and_unsorted_rows(self) -> None:
        rng = np.random.default_rng(202616)
        events = rng.integers(0, 40, size=(8192, 3), dtype=np.int32)
        events[:, 2] = np.arange(len(events)) // 128 * 86400
        ids = rng.integers(0, 41, size=(500, 31), dtype=np.int32)
        rows = np.sort(rng.choice(len(events), len(ids), replace=False)).astype(np.int64)
        ref = original(events, rows, ids, CONFIG)
        query = events[rows]
        perm = np.lexsort((query[:, 1], query[:, 0], query[:, 2]))
        output = np.empty_like(ref)
        values = predict(events, rows[perm], ids[perm], threads=3, out=output)
        self.assertIs(values, output)
        np.testing.assert_array_equal(values, ref[perm])

    def test_rejects_unsorted_timestamps_and_bad_buffer(self) -> None:
        events = np.array([[1, 2, 0], [3, 0, 1]], np.int32)
        rows = np.arange(2, dtype=np.int64)
        ids = np.ones((2, 3), np.int32)
        with self.assertRaises(ValueError):
            predict(events, rows[::-1], ids)
        with self.assertRaises(ValueError):
            predict(events, rows, ids, out=np.empty((2, 3, 3), np.float32))
        with self.assertRaises(ValueError):
            predict(events, rows, ids, threads=0)
