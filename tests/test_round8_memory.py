import unittest

import numpy as np

from round8 import memory


def replay(events: list[list[int]], rows: list[int], candidates: list[list[int]],
           weights: list[float] | None = None, base: np.ndarray | None = None) -> np.ndarray:
    e = np.array(events, np.int32)
    ids = np.array(candidates, np.int32)
    w = np.ones(len(e), np.float32) if weights is None else np.array(weights, np.float32)
    if base is None:
        base = np.zeros((*ids.shape, 64), np.float16)
    x = np.full((*ids.shape, 128), np.nan, np.float16)
    n = int(max(e[:, :2].max(), ids.max())) + 1
    memory.replay(e, w, np.array(rows, np.int64), n, ids, base.view(np.uint16), x.view(np.uint16))
    if not np.isfinite(x).all():
        raise AssertionError("Missing or nonfinite feature")
    return x.astype(np.float32)


class MemoryTests(unittest.TestCase):
    def test_only_shared_prefix_is_copied(self) -> None:
        base = np.arange(2 * 3 * 64, dtype=np.float16).reshape(2, 3, 64) - 100
        base[:, :, 32:] = np.nan
        x = replay([[0, 1, 0], [0, 2, 1]], [0, 1], [[1, 2, 3], [2, 1, 3]], base=base)
        np.testing.assert_array_equal(x[:, :, :32], base[:, :, :32])
        self.assertEqual(x[0, 0, 63], 1)
        self.assertEqual(x[1, 0, 63], 0)

    def test_same_second_is_hidden_until_next_query_time(self) -> None:
        events = [[0, 1, 0], [0, 1, 21], [0, 2, 21], [0, 1, 22]]
        x = replay(events, [1, 2, 3], [[1, 2]] * 3, [3, 13, 17, 20])
        changed = [[0, 1, 0], [0, 3, 21], [0, 1, 21], [1, 0, 23]]
        y = replay(changed, [1, 2], [[1, 2]] * 2, [3, 23, 27, 30])
        np.testing.assert_array_equal(x[:2], y)
        np.testing.assert_array_equal(x[0], x[1])
        np.testing.assert_array_equal(x[:, :, 37], [[3, 0], [3, 0], [13, 17]])

    def test_scoring_cannot_change_memory(self) -> None:
        events = [[0, 1, 0], [2, 0, 1], [0, 2, 2], [0, 3, 3]]
        x = replay(events, [2, 3], [[2, 1, 0], [3, 2, 1]])
        y = replay(events, [2, 3], [[1, 4, 2], [2, 1, 3]])
        np.testing.assert_array_equal(x[0, [0, 1]], y[0, [2, 0]])
        np.testing.assert_array_equal(x[1], y[1, [2, 0, 1]])
        np.testing.assert_array_equal(x[1, 1], replay(events, [3], [[2]])[0, 0])
        np.testing.assert_array_equal(x[:, 0, 112:], x[:, 2, 112:])

    def test_co_visit_counts_first_contacts_in_either_order(self) -> None:
        events = [[0, 1, 0], [2, 1, 1], [2, 3, 2], [2, 3, 3], [4, 3, 4],
                  [4, 1, 5], [4, 3, 6], [0, 3, 10]]
        f = replay(events, [7], [[3, 5]])[0]
        # Sources 2 and 4 both visited 1 and 3. Repeats affect degree only.
        norm = 2 / np.sqrt(3 * 4)
        expected = np.log1p([2, 2, 2, 1, 1000 * norm, 1000 * norm, 5])
        np.testing.assert_allclose(f[0, 48:55], expected, rtol=1e-3)
        self.assertEqual(f[0, 55], 1)
        np.testing.assert_array_equal(f[1, 48:56], 0)

    def test_directed_paths_and_latest_intermediary(self) -> None:
        events = [[0, 1, 1], [0, 2, 2], [2, 3, 3], [2, 3, 4],
                  [3, 2, 5], [3, 1, 6], [0, 3, 10]]
        f = replay(events, [6], [[3]])[0, 0]
        norm = 3 / np.sqrt(5) + 1 / np.sqrt(3)
        np.testing.assert_allclose(f[56:62], np.log1p([2, 2, 2, 4, norm, 3]), rtol=1e-3)

    def test_historical_weight_moments_direction_and_streak(self) -> None:
        events = [[0, 1, 0], [2, 1, 1], [1, 0, 2], [0, 3, 3], [0, 3, 3], [0, 1, 4]]
        f = replay(events, [5], [[1]], [2, 6, -1, 4, 6, 100])[0, 0]
        expected = [4, 4, 0, np.sqrt(8 / 3), 2, 2, -1, np.log(3), 1, np.log(3)]
        np.testing.assert_allclose(f[32:42], expected, rtol=1e-3)
        self.assertEqual(f[44], 1)
        np.testing.assert_allclose(f[120:127], np.log1p([3, 1, 2, 2, 1, 2, 3]), rtol=1e-3)
        self.assertAlmostEqual(f[127], 1 / 3, places=3)

    def test_eight_clocks_sum_events_including_duplicates(self) -> None:
        events = [[0, 1, 0], [0, 1, 0], [1, 0, 20], [0, 2, 100],
                  [2, 1, 200], [1, 3, 250], [0, 1, 300]]
        f = replay(events, [6], [[1]])[0, 0]
        spans = np.array([300, 7200, 86400, 259200, 604800, 1209600, 2592000, 31536000])
        for offset, ages in [(64, [300, 300, 100]), (72, [280, 50]), (80, [300, 300]),
                             (88, [280]), (112, [300, 300, 200])]:
            mass = np.exp(-np.array(ages)[:, None] / spans).sum(0)
            np.testing.assert_allclose(f[offset:offset+8], np.log1p(mass), rtol=1e-3)

    def test_calendar_rollover_duplicates_and_hour_shift(self) -> None:
        day = 86400
        t = 100 * day
        events = [[0, 1, t - 60 * day], [0, 1, t - 28 * day],
                  [1, 0, t - 7 * day + 3600], [0, 1, t - day], [0, 1, t - day],
                  [0, 1, t], [0, 1, t + 30 * day]]
        x = replay(events, [5, 6], [[1], [1]])[:, 0]
        np.testing.assert_allclose(x[0, 96:104], np.log1p([2, 0, 0, 0, 0, 0, 0, 1]), rtol=1e-3)
        np.testing.assert_allclose(x[0, 104:112], np.log1p([0, 0, 0, 0, 1, 0, 0, 0]), rtol=1e-3)
        np.testing.assert_array_equal(x[1, 96:112], 0)

    def test_sparse_index_growth_preserves_old_edges_and_co_visits(self) -> None:
        events = [[0, i, i] for i in range(1, 801)] + [[801, 1, 801], [801, 2, 802]]
        x = replay(events, [799, 801], [[800, 1], [2, 1]])
        np.testing.assert_array_equal(x[0, :, 37], [0, 1])
        np.testing.assert_allclose(x[1, 0, [48, 54]], np.log1p([1, 800]), rtol=1e-3)
