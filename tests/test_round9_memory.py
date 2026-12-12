import unittest

import numpy as np

from round9 import paths


def replay(events: list[list[int]], rows: list[int], ids: list[list[int]]) -> np.ndarray:
    stream = np.array(events, np.int32)
    candidates = np.array(ids, np.int32)
    n = int(max(stream[:, :2].max(), candidates.max())) + 1
    out = np.full((*candidates.shape, 4, 16), 173, np.uint8)
    paths.replay(stream, np.array(rows, np.int64), n, candidates, out)
    return out


def encoded(*values: float) -> np.ndarray:
    return np.minimum(255, np.floor(12 * np.log1p(values) + .5)).astype(np.uint8)


class PathMemoryTests(unittest.TestCase):
    def test_current_bucket_is_hidden_then_entirely_visible(self) -> None:
        events = [[0, 1, 0], [0, 2, 7], [1, 2, 7], [0, 2, 7], [0, 2, 8]]
        x = replay(events, [1, 3, 4], [[2]] * 3)
        np.testing.assert_array_equal(x[:2], 0)
        changed = [[0, 1, 0], [0, 3, 7], [2, 1, 7], [0, 1, 7], [1, 3, 10]]
        np.testing.assert_array_equal(x[:2], replay(changed, [1, 3], [[2]] * 2))
        # The two visits to 2 move it ahead of 1 and each creates a 1 -> 2 transition.
        values = encoded(2, 1, 8, 1, 1, 1, 1, 0, 0, 2, 1, 0, 0, 2000 / np.sqrt(3), 7)
        np.testing.assert_array_equal(x[2, 0, 0], np.r_[np.uint8(255), values])
        np.testing.assert_array_equal(x[2, 0, 1:], 0)

    def test_all_fields_with_direct_and_reverse_evidence(self) -> None:
        events = [[0, 1, 1], [1, 2, 2], [2, 1, 3], [0, 1, 4], [1, 2, 5],
                  [3, 1, 6], [3, 2, 7], [3, 2, 8], [3, 1, 9], [0, 2, 20]]
        x = replay(events, [9], [[2, 4]])[0]
        # Node 3 creates two forward transitions and one reverse transition.
        values = encoded(1, 2, 16, 5, 2, 2, 15, 1, 17, 2, 12, 1, 11, 3000 / np.sqrt(20), 5)
        np.testing.assert_array_equal(x[0, 0], np.r_[np.uint8(255), values])
        np.testing.assert_array_equal(x[0, 1:], 0)
        np.testing.assert_array_equal(x[1], 0)

    def test_earlier_ties_follow_file_order(self) -> None:
        events = [[0, 1, 0], [3, 1, 1], [3, 2, 1], [0, 2, 3]]
        forward = replay(events, [3], [[2]])[0, 0, 0]
        events[1], events[2] = events[2], events[1]
        reverse = replay(events, [3], [[2]])[0, 0, 0]
        np.testing.assert_array_equal(forward[10:14], encoded(1, 2, 0, 0))
        np.testing.assert_array_equal(reverse[10:14], encoded(0, 0, 1, 2))

    def test_transition_uses_eight_slots_before_skipping_same_target(self) -> None:
        events = [[20, 1, 1], [21, 2, 2], [22, 3, 3]]
        events += [[10, i, i + 3] for i in range(1, 10)]
        events += [[10, 11, 13], [10, 11, 14], [20, 11, 20], [21, 11, 20], [22, 11, 20]]
        x = replay(events, [14, 15, 16], [[11]] * 3)[:, 0]
        # Last eight before the first 11 are 9..2. Next time they are 11, 9..3.
        np.testing.assert_array_equal(x[0], 0)
        np.testing.assert_array_equal(x[1, 0, 10:12], encoded(1, 7))
        np.testing.assert_array_equal(x[2, 0, 10:12], encoded(2, 6))

    def test_first_four_supported_neighbors_within_sixteen_distinct_targets(self) -> None:
        events = [[0, i, i] for i in range(1, 18)]
        events += [[i, 50, 30] for i in (1, 2, 3, 4, 7, 10, 13, 15)]
        events += [[1, 51, 31], [2, 51, 31], [0, 50, 40]]
        x = replay(events, [len(events) - 1], [[50, 51]])[0]
        # Ranks count unsupported neighbors too. The first four matches are 15, 13, 10, 7.
        np.testing.assert_array_equal(x[0, :, 0], 255)
        np.testing.assert_array_equal(x[0, :, 1], encoded(3, 5, 8, 11))
        np.testing.assert_array_equal(x[0, :, 3], encoded(25, 27, 30, 33))
        np.testing.assert_array_equal(x[1, 0, 1:4], encoded(16, 1, 38))
        np.testing.assert_array_equal(x[1, 1:], 0)

    def test_repeated_targets_move_to_front_and_endpoints_are_skipped(self) -> None:
        events = [[0, 1, 0], [0, 3, 1], [0, 0, 2], [0, 2, 3],
                  [2, 2, 4], [0, 3, 5], [0, 2, 7]]
        x = replay(events, [6], [[2]])[0, 0]
        # Recency order is 3, 2, 0, 1. Both 2 and 0 have direct evidence but are endpoints.
        np.testing.assert_array_equal(x[0, 1:4], encoded(1, 2, 2))
        np.testing.assert_array_equal(x[1, 1:4], encoded(4, 1, 7))
        np.testing.assert_array_equal(x[2:], 0)

    def test_candidate_reads_do_not_affect_other_candidates_or_future_queries(self) -> None:
        events = [[0, 1, 1], [1, 2, 2], [1, 3, 3], [0, 2, 4], [0, 3, 5]]
        x = replay(events, [3, 4], [[2, 3, 4], [3, 2, 1]])
        y = replay(events, [3, 4], [[5, 3, 2], [2, 1, 3]])
        np.testing.assert_array_equal(x[0, :2], y[0, [2, 1]])
        np.testing.assert_array_equal(x[1], y[1, [2, 0, 1]])
        np.testing.assert_array_equal(x[1, 0], replay(events, [4], [[3]])[0, 0])

    def test_old_ages_saturate_and_missing_ages_are_zero(self) -> None:
        events = [[1, 2, 0], [0, 1, 1], [0, 2, 2_000_000_000]]
        x = replay(events, [2], [[2]])[0, 0, 0]
        np.testing.assert_array_equal(x[[3, 7, 9, 11, 13]], [255, 255, 0, 0, 0])
        self.assertEqual(x[15], encoded(1)[0])

    def test_evicted_target_reuses_lifetime_count_after_index_growth(self) -> None:
        events = [[0, 2, 0], [1, 2, 1]] + [[0, i, i] for i in range(3, 303)]
        events += [[0, 2, 303], [0, 1, 304]]
        x = replay(events, [len(events) - 1], [[1]])[0, 0, 0]
        np.testing.assert_array_equal(x[1:4], encoded(1, 2, 1))
        # Candidate 1 has no incoming edge, but 1 -> 2 still supports the path.
        np.testing.assert_array_equal(x[6:10], encoded(0, 0, 1, 303))
        self.assertEqual(x[14], 0)

    def test_reject_invalid_or_unsorted_history(self) -> None:
        for first in [[-1, 0, 0], [0, -1, 0], [0, 1, -1], [0, 1, 2]]:
            with self.subTest(first=first), self.assertRaises(ValueError):
                replay([first, [0, 2, 1]], [1], [[2]])

    def test_reject_invalid_rows_candidates_and_output(self) -> None:
        events = np.array([[0, 1, 0], [0, 2, 1]], np.int32)
        for rows, target, width in [([1, 0], 1, 16), ([2], 1, 16), ([1], -1, 16),
                                    ([1], 3, 16), ([1], 1, 15)]:
            with self.subTest(rows=rows, target=target, width=width):
                ids = np.full((len(rows), 1), target, np.int32)
                out = np.empty((*ids.shape, 4, width), np.uint8)
                with self.assertRaises(ValueError):
                    paths.replay(events, np.array(rows, np.int64), 3, ids, out)
