import unittest

import numpy as np

from round13 import count_native
from round13.count import vocabulary


def reference(prefix: np.ndarray, source: int, dest: int, t: int, use_cont: bool) -> np.ndarray:
    """Recount small histories from scratch with explicit dense decayed tables."""
    vocab, tau, scale = 6, 3.5, 1.2
    pop = np.zeros(vocab)
    visits = np.zeros((vocab, vocab))
    transitions = np.zeros_like(visits)
    co = np.zeros_like(visits)
    histories = [[] for _ in range(vocab)]
    last = np.full((vocab, vocab), -1)
    for u, v, at in prefix:
        mass = np.exp((at-t) / tau)
        pop[v] += mass
        visits[u, v] += mass
        last[u, v] = at
        if histories[u]:
            transitions[histories[u][-1], v] += mass
        for prev in histories[u][-5:]:
            co[prev, v] += mass
        histories[u].append(v)

    marginal = (pop[dest]+1) / (pop.sum()+vocab)
    backoff = ((np.count_nonzero(transitions[:, dest])+1) /
               (np.count_nonzero(transitions)+vocab)) if use_cont else marginal

    def conditional(row: np.ndarray) -> float:
        return np.log((row[dest]+backoff)/(row.sum()+1))

    def recency(at: int, factor: float = 1.) -> float:
        return np.exp((at-t)/(factor*scale)) if at >= 0 else 0.

    positions = histories[source][-5:][::-1]
    result = np.zeros(12)
    result[0:2] = np.log(marginal), conditional(visits[source])
    for k, v in enumerate(positions):
        result[k+2] = conditional(transitions[v])
    result[7] = conditional(co[positions].sum(axis=0))
    at = last[source, dest]
    result[8:12] = recency(at), recency(last[:, dest].max()), recency(at, .1), recency(at, 10.)
    return result


class SmoothedCountTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events = np.array([
            (1, 1, 0), (1, 2, 1), (1, 2, 1), (2, 1, 1), (2, 2, 3), (1, 3, 3),
            (1, 4, 3), (1, 2, 4), (1, 5, 5), (2, 3, 7), (1, 2, 9), (3, 5, 9),
        ], np.int32)
        self.rows = np.arange(len(self.events), dtype=np.int64)
        self.ids = np.column_stack((self.events[:, 1], np.tile(
            np.arange(6, dtype=np.int32), (len(self.events), 1))))

    def history(self, all_features: bool = True) -> count_native.CountHistory:
        return count_native.CountHistory(6, 6, 3.5, 1.2, all_features)

    def test_direct_recount_ties_repeats_and_truncated_window(self) -> None:
        x = self.history().replay(self.events, self.rows, self.ids, -1, False)
        for i, (u, _, t) in enumerate(self.events):
            prefix = self.events[self.events[:, 2] < t]
            for j, z in enumerate(self.ids[i]):
                for mode in range(2):
                    expected = reference(prefix, u, z, t, bool(mode))
                    np.testing.assert_allclose(x[mode, i, j], expected, rtol=1e-6)
        np.testing.assert_array_equal(x[:, 1], x[:, 2])

    def test_train_differences_and_selected_variant(self) -> None:
        x = self.history().replay(self.events, self.rows, self.ids, -1, False)
        delta = self.history().replay(self.events, self.rows, self.ids, -1, True)
        np.testing.assert_array_equal(delta, (x[:, :, :1]-x[:, :, 1:]).transpose(0, 2, 1, 3))
        for mode in range(2):
            y = self.history(False).replay(self.events, self.rows, self.ids, mode, False)
            np.testing.assert_array_equal(y[0, :, :, :9], x[mode, :, :, :9])
            np.testing.assert_array_equal(y[0, :, :, 9:], 0)

    def test_subset_rows_and_no_split_of_timestamps(self) -> None:
        h = self.history()
        h.replay(self.events[:4], self.rows[:1], self.ids[:1], -1, False)
        y = h.replay(self.events[4:], self.rows[4:]-4, self.ids[4:], -1, False)
        x = self.history().replay(self.events, self.rows, self.ids, -1, False)
        np.testing.assert_array_equal(x[:, 4:], y)
        with self.assertRaises(ValueError):
            h.replay(self.events[-1:], self.rows[:1], self.ids[-1:], 0, False)

    def test_sampler_excludes_all_simultaneous_positives(self) -> None:
        rows = self.rows[6:]
        ids = count_native.draws(self.events, rows, 0, 5, 100, 0)
        np.testing.assert_array_equal(ids[:, 0], self.ids[rows, 0])
        self.assertFalse(np.isin(ids[0, 1:], [3, 4]).any())
        np.testing.assert_array_equal(ids, count_native.draws(self.events, rows, 0, 5, 100, 0))

    def test_vocab_includes_known_nodes_from_validation_and_ignores_test(self) -> None:
        events = np.array([(3, 1, 0), (4, 2, 1), (1, 3, 2), (1, 4, 3)], np.int32)
        self.assertEqual(vocabulary(events, 2, 3), (5, [1, 3]))
        events[-1, :2] = 900
        self.assertEqual(vocabulary(events, 2, 3), (5, [1, 3]))
        events[0, 0] = 4
        with self.assertRaises(ValueError):
            vocabulary(events, 2, 3)

    def test_adam_first_step_clipping_and_early_stop(self) -> None:
        train = np.zeros((3, 12), dtype=np.float32)
        train[:, :2] = [6, -8]
        val = np.zeros((1, 3, 12), dtype=np.float32)
        val[0, 0, 0] = 1
        val[0, 2, 0] = 1
        w, best, curve = count_native.fit(train, val, 7)
        np.testing.assert_allclose(w[:2], [.006/(.6+1e-8), -.008/(.8+1e-8)], rtol=1e-12)
        np.testing.assert_array_equal(w[2:], 0)
        self.assertEqual((best, len(curve)), (1, 11))
        np.testing.assert_allclose(curve, 2/3)
