import unittest
from unittest.mock import patch

import numpy as np

from round16.audit_candidates import inspect, reference, verify_events


class CandidateAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events = np.array([[5, 1, 0], [3, 4, 1], [2, 1, 2], [2, 1, 2],
                                [2, 3, 2], [0, 2, 3]], np.int32)
        self.rows = np.array([2, 4, 5], np.int64)
        self.mult = np.array([2, 1, 1], np.int32)

    def test_weighted_violations_across_chunk_boundary(self) -> None:
        # Destination 2 first occurs later and node 5 is only ever a source.
        ids = np.array([[1, 3, 3, 2, 5], [3, 1, 4, 2, 3], [2, 1, 4, 3, 5]], np.int32)
        verify_events(self.events, self.rows, self.mult, True)
        refs = reference(self.events, self.rows)
        with patch("round16.audit_candidates.BLOCK", 1):
            data = inspect(self.events[self.rows], ids, self.mult, *refs)
        self.assertEqual(data["negative_positions"], 16)
        self.assertEqual(data["repeated"], dict(positions=2, events=2, lists=1))
        self.assertEqual(data["no_prior_destination"], dict(positions=11, events=4, lists=3))
        self.assertEqual(data["positive"]["positions"], 1)
        self.assertEqual(data["other_simultaneous"]["positions"], 5)
        self.assertEqual(data["simultaneous"]["positions"], 6)
        self.assertEqual(data["first_at_query"]["positions"], 5)
        self.assertEqual(data["first_later"]["positions"], 3)
        self.assertEqual(data["never_destination"]["positions"], 3)

    def test_wrong_weights_fail_even_when_total_is_unchanged(self) -> None:
        with self.assertRaises(ValueError):
            verify_events(self.events, self.rows, np.array([1, 2, 1]), True)
        with self.assertRaises(ValueError):
            verify_events(self.events, self.rows, self.mult, False)

    def test_history_preserves_millisecond_ties_and_direction(self) -> None:
        events = self.events.astype(np.int64)
        events[:, 2] += 2_678_390_000
        rows = np.arange(2, 6)
        ids = np.array([[1, 4], [1, 4], [3, 4], [2, 3]], np.int32)
        weights = np.ones(4, np.int32)
        verify_events(events, rows, weights, False)
        stats = inspect(events[rows], ids, weights, *reference(events, rows))
        for key in ("simultaneous", "repeated", "no_prior_destination"):
            self.assertEqual(stats[key]["positions"], 0)
