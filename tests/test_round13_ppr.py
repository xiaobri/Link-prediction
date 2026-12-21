import unittest

import numpy as np

from round13.ppr import CONFIGS, Config, google_batches, predict, reciprocal, sample_positions


def reference(e: np.ndarray, src: int, t: int, cfg: Config) -> np.ndarray:
    # Independent dense recurrence, using explicit event age at this query.
    a = np.zeros((6, 6), np.float64)
    for u, v, stamp in e:
        if stamp >= t or u == v:
            continue
        w = 1 if cfg.half_life_days is None else 2. ** ((stamp - t) / (cfg.half_life_days * 86400))
        a[u, v] = a[v, u] = a[u, v] + w if cfg.aggregate == "sum" else w
    degree = a.sum(1, keepdims=True)
    transition = a / np.where(degree == 0, 1, degree)
    origin = np.eye(6)[src]
    p = origin
    for _ in range(cfg.steps):
        p = cfg.restart * origin + (1 - cfg.restart) * (p @ transition)
    return p


class PPRTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events = np.array([[0, 1, 0], [0, 0, 1], [0, 2, 2], [1, 0, 3],
                                [2, 4, 3], [0, 3, 4], [0, 4, 4], [4, 2, 4],
                                [5, 0, 5], [0, 1, 6]], dtype=np.int32)
        self.events[:, 2] *= 86400
        self.rows = np.arange(len(self.events), dtype=np.int64)
        self.ids = np.tile(np.array([1, 2, 3, 0, 4, 1, 5], np.int32), (len(self.rows), 1))

    def test_paper_configs_against_dense(self) -> None:
        for cfg in [*CONFIGS.values(), Config(1, 0, 1, "sum")]:
            expected = np.stack([reference(self.events, u, t, cfg)[ids]
                                 for (u, _, t), ids in zip(self.events, self.ids)])
            actual = predict(self.events, self.rows, self.ids, cfg, threads=2)
            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)
            np.testing.assert_array_equal(actual, predict(self.events, self.rows, self.ids, cfg))

    def test_timestamp_and_future_excluded(self) -> None:
        changed = self.events.copy()
        changed[5:, 1] = 5
        cfg = CONFIGS["Flickr"]
        a = predict(self.events, self.rows, self.ids, cfg)
        b = predict(changed, self.rows, self.ids, cfg)
        np.testing.assert_array_equal(a[:8], b[:8])
        np.testing.assert_array_equal(a[5], a[6])

    def test_reordered_candidates_and_isolated_restart(self) -> None:
        for cfg in CONFIGS.values():
            scores = predict(self.events, self.rows, self.ids, cfg)
            reversed_scores = predict(self.events, self.rows, self.ids[:, ::-1], cfg)
            np.testing.assert_array_equal(reversed_scores, scores[:, ::-1])
            # The only surviving mass at a source without outgoing edges is restart.
            np.testing.assert_array_equal(scores[0], cfg.restart * (self.ids[0] == 0))

    def test_duplicate_negatives_and_ties(self) -> None:
        rr = reciprocal(np.array([[.2, .4, .2, .2, .1], [0., 0., 0., 0., 0.]]))
        np.testing.assert_array_equal(rr, [1/3, 1/3])

    @unittest.skipIf(np.finfo(np.longdouble).maxexp <= 8000, "Needs extended exponent range")
    def test_taobao_timestamp_range(self) -> None:
        events = np.array([[0, 1, 0], [2, 3, 0], [0, 4, 7000 * 86400],
                           [0, 2, 7001 * 86400], [2, 4, 7001 * 86400]], np.int32)
        ids = np.tile(np.arange(5, dtype=np.int32), (2, 1))
        scores = predict(events, np.array([3, 4], np.int64), ids, CONFIGS["Taobao"])
        self.assertGreater(scores[0, 4], .5)
        self.assertGreater(scores[1, 3], .5)
        np.testing.assert_allclose(scores.sum(1), np.ones(2), atol=1e-13)

    def test_chronology(self) -> None:
        with self.assertRaises(ValueError):
            predict(self.events[::-1], self.rows, self.ids, CONFIGS["Flickr"])

    def test_diagnostic_batches_keep_complete_timestamps(self) -> None:
        events = np.zeros((540, 3), np.int32)
        events[:, 2] = np.arange(540)
        events[259:262, 2] = 259
        grouped = google_batches(events, 4)
        np.testing.assert_array_equal(grouped[:4], events[:4])
        np.testing.assert_array_equal(grouped[4:262, 2], 4)
        np.testing.assert_array_equal(grouped[262:518, 2], 262)
        np.testing.assert_array_equal(grouped[518:, 2], 518)
        self.assertEqual(events[261, 2], 259)

    def test_sample_includes_unscored_history(self) -> None:
        rows = np.array([3, 7, 9], np.int64)
        timing = {}
        for cfg in CONFIGS.values():
            scores = predict(self.events, rows, self.ids[rows], cfg, threads=2, timing=timing)
            expected = predict(self.events, self.rows, self.ids, cfg)
            np.testing.assert_array_equal(scores, expected[rows])
            self.assertGreaterEqual(timing["propagation_seconds"], 0.)
        positions = sample_positions(16000)
        self.assertEqual(len(positions), 4096)
        self.assertTrue(np.all(np.diff(positions) > 0))
        np.testing.assert_array_equal(positions, sample_positions(16000))
