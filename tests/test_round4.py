import unittest

import numpy as np
import torch

from round4.calibrate import adjust, fit_gate
from round4.config import BASE, ORDERED, TEST
from round4.model import backbone, densities, infer_mixture, proposal_offset
from round4.report import resample
from round4.run import predict_all, ranking
from round4.sample import Pool
from round4.stream import Replay
from round4.reddit import to_events


class ReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = Replay(15, np.zeros((2, 384), np.int8), 10, 1.)

    def scores(self, t: int) -> np.ndarray:
        out = np.empty((1, 3, 54), np.float32)
        self.state.score(np.array([1], np.int32), np.array([[2, 3, 4]], np.int32), t, out)
        return out[0]

    def test_edge_order_and_time(self) -> None:
        self.state.update(np.array([[1, 2, 1, 1], [1, 3, 2, 1], [1, 2, 3, 1]], np.int32))
        with self.assertRaises(ValueError):
            self.scores(3)
        x = self.scores(4)
        self.assertEqual(x[:, 38].tolist(), [1., 0., 0.])
        self.assertEqual(x[:, 39].tolist(), [0., 1., 0.])
        self.assertAlmostEqual(x[1, 40], np.log(2), places=5)
        self.assertAlmostEqual(x[0, 44], np.log(3), places=5)
        self.assertAlmostEqual(x[1, 47], np.log(2), places=5)
        self.assertTrue(np.isfinite(x).all())

    def test_no_transition_inside_timestamp(self) -> None:
        self.state.update(np.array([[1, 2, 1, 1], [5, 2, 1, 1], [5, 3, 1, 1]], np.int32))
        self.assertEqual(self.scores(2)[1, 47], 0.)
        self.state.update(np.array([[6, 2, 3, 1], [6, 3, 4, 1]], np.int32))
        self.assertAlmostEqual(self.scores(5)[1, 47], np.log(2), places=5)

    def test_reddit_time_coding(self) -> None:
        a = np.array([[1, 2, t] for t in (0, 1, 1, 2, 10, 2678390016)], np.int64)
        coded = to_events(a)
        np.testing.assert_array_equal(np.diff(coded[:, 2]) == 0, np.diff(a[:, 2]) == 0)
        self.assertTrue((np.diff(coded[:, 2]) >= 0).all())

    def test_sampling_excludes_all_current_positives(self) -> None:
        e = np.array([[1, j, 1, 1] for j in range(3, 170)]
                     + [[1, 3, 2, 1], [1, 4, 2, 1], [1, 170, 2, 1], [2, 171, 3, 1]], np.int32)
        pool = Pool(e)
        for mode in TEST:
            cand, _ = pool.sample_lists(np.array([167, 168]), 101, 8, mode)
            for row in cand:
                self.assertEqual(len(np.unique(row)), 101)
                self.assertFalse(set(row[1:]) & {1, 3, 4, 170, 171})

    def test_disjoint_query_triples(self) -> None:
        events = [[1, 3, 1, 1]] + [[2, 3, t, 1] for t in range(2, 45) for _ in range(2)]
        pool = Pool(np.asarray(events, np.int32))
        old = pool.queries(1, 44, 20, 2703)
        fresh = pool.queries(1, 44, 20, 4200, skip=2703)
        self.assertFalse(set(pool.e[old, 2]) & set(pool.e[fresh, 2]))


class RankingTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(8)
        self.x = torch.rand(96, 12, 54)
        self.x[..., 0] = (self.x[..., 0] > .8).float()
        self.m = torch.full((96,), 450.)
        self.z = torch.randn(96, 12)

    def test_frequency_correction_uniform(self) -> None:
        q = densities(self.x)
        offset = proposal_offset(q, torch.tensor([[1., 0., 0.]]), self.m)
        torch.testing.assert_close(offset, offset[:, :1].expand_as(offset))
        w, _ = infer_mixture(q, self.z, self.m)
        torch.testing.assert_close(w.sum(1), torch.ones(len(w)))

    def test_gate_keeps_within_group_differences(self) -> None:
        self.x[0, :, 0] = 1
        self.x[1, :, 0] = 0
        gate = fit_gate(self.z, self.x, self.m)
        y = adjust(self.z, self.x, self.m, gate)
        torch.testing.assert_close(y[:2], self.z[:2])
        diff = y - self.z
        self.assertTrue((diff[self.x[..., 0] == 0] == 0).all())
        for row, mask in zip(diff, self.x[..., 0] > 0):
            delta = row[mask]
            if len(delta):
                torch.testing.assert_close(delta, delta[0].expand_as(delta))

    def test_unordered_inference(self) -> None:
        gate = fit_gate(self.z, self.x, self.m)
        n = len(ORDERED)
        model = {"ordered": ((backbone(n).eval(), torch.zeros(n), torch.ones(n)), gate)}
        order = torch.rand(96, 12).argsort(1)
        rows = torch.arange(96)[:, None]
        a = predict_all(model, self.x, self.m)
        b = predict_all(model, self.x[rows, order], self.m)
        for k in a:
            torch.testing.assert_close(a[k][rows, order], b[k], rtol=1.e-5, atol=2.e-5)
        self.assertNotIn("ordered_gate", predict_all(model, self.x, None))

    def test_no_text_in_structural_scores(self) -> None:
        for cols in (BASE, ORDERED):
            self.assertFalse(set(cols) & set(range(24, 34)))

    def test_expected_ties(self) -> None:
        result = ranking(np.ones((2, 3)))
        np.testing.assert_allclose(result["mrr"], (1 + .5 + 1 / 3) / 3)
        np.testing.assert_allclose(result["hits1"], 1 / 3)

    def test_paired_resampling(self) -> None:
        diff = np.array([[-1., 1.], [1., -1.], [0., 0.]])
        self.assertTrue((resample(diff, np.array([1, 1, 2]), 0, 100) == 0).all())
