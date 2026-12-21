import math
import unittest

import numpy as np

from round15.age import RECENT, weights


def reference(events: np.ndarray, rows: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Independent direct prefix implementation for tiny streams."""
    result = np.zeros(ids.shape, dtype=np.float32)
    for i, row in enumerate(rows):
        source, _, t = events[row]
        arrivals: dict[int, list[int]] = {}
        for u, v, when in events:
            if when < t:
                for node in {u, v}:
                    arrivals.setdefault(node, []).append(int(t - when))
        if not arrivals:
            continue
        age = {node: np.mean(a[-RECENT:]) for node, a in arrivals.items()}
        scale = np.mean(list(age.values()))
        h = {node: math.exp(1 - value / scale) for node, value in age.items()}
        for j, dst in enumerate(ids[i]):
            q = .5 * (h.get(source, 0.) + h.get(dst, 0.))
            result[i, j] = q / (1 + q)
    return result


class AgeGateTests(unittest.TestCase):
    def test_ties_cold_nodes_and_duplicates(self) -> None:
        e = np.array([[1, 2, 3], [3, 4, 5], [1, 5, 5], [3, 2, 5]])
        rows = np.array([3, 0, 1, 2])
        ids = np.tile([2, 5, 2], (4, 1))
        a = weights(e, rows, ids)
        self.assertEqual(a.dtype, np.float32)
        np.testing.assert_array_equal(a[1], 0)
        np.testing.assert_array_equal(a[:, 0], a[:, 2])
        np.testing.assert_allclose(a[2], [1/3, 0, 1/3])
        np.testing.assert_allclose(a[3], [.5, 1/3, .5])
        np.testing.assert_array_equal(a[0], a[2])

    def test_matches_recount_with_repeated_edges_and_self_loops(self) -> None:
        rng = np.random.default_rng(590)
        e = rng.integers(0, 6, (211, 3), dtype=np.int32)
        e[:, 2] = 1_000_000_000 + np.arange(len(e)) // 3
        rows = rng.integers(0, len(e), size=42)
        ids = rng.integers(0, 8, (len(rows), 101), dtype=np.int32)
        np.testing.assert_allclose(weights(e, rows, ids), reference(e, rows, ids),
                                   rtol=1e-6, atol=1e-7)

    def test_scale_permutation_and_prefix_invariance(self) -> None:
        e = np.array([[1, 2, 1], [1, 3, 3], [1, 4, 6], [8, 2, 9], [1, 3, 10]])
        rows = np.array([2, 3, 4])
        ids = np.tile([2, 3, 4], (3, 1))
        a = weights(e, rows, ids)
        self.assertGreater(a[0, 1], a[0, 0])
        scaled = e.copy()
        scaled[:, 2] = e[:, 2] * 86400 + 400
        np.testing.assert_array_equal(a, weights(scaled, rows, ids))
        np.testing.assert_array_equal(a[:, ::-1], weights(e, rows, ids[:, ::-1]))
        np.testing.assert_array_equal(a[:1], weights(e[:3], rows[:1], ids[:1]))

    def test_rejects_bad_inputs(self) -> None:
        e = np.array([[1, 2, 3], [2, 3, 4]])
        ids = np.array([[2, 4]])
        rows = np.array([1])
        with self.assertRaises(ValueError):
            weights(e[::-1], rows, ids)
        with self.assertRaises(ValueError):
            weights(e, np.array([-1]), ids)
        with self.assertRaises(ValueError):
            weights(e, rows, -ids)
        with self.assertRaises(ValueError):
            weights(e, rows, ids.astype(float))
        with self.assertRaises(ValueError):
            weights(e, rows, ids[:0])
