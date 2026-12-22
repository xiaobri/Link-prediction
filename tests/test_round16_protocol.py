import unittest

import numpy as np
import torch

from round13.ppr import CONFIGS
from round15 import correction, counts
from round15.audit import reference
from round15.small_fit import replay as previous_replay
from round16.protocol import cutoffs, uniform
from round16.rank import KEYS, parameters, rank
from round16.replay import replay
from round16.taobao import predict


class ProtocolTests(unittest.TestCase):
    def test_no_new_destinations_or_simultaneous_positives(self) -> None:
        events = np.array(
            [
                [1, 2, 1],
                [1, 3, 1],
                [1, 4, 1],
                [1, 5, 2],
                [3, 2, 2],
                [1, 2, 2],
                [1, 4, 3],
                [3, 6, 3],
            ],
            np.int32,
        )
        rows = np.array([5, 3, 4, 6], np.int64)
        ids = uniform(events, rows, count=2)
        for r, result in zip(rows, ids, strict=True):
            u, v, t = events[r]
            self.assertEqual(result[0], v)
            pool = set(events[events[:, 2] < t, 1]) - set(
                events[(events[:, 0] == u) & (events[:, 2] == t), 1]
            )
            self.assertTrue(set(result[1:]).issubset(pool))
            self.assertEqual(len(set(result)), 3)
        np.testing.assert_array_equal(ids, uniform(events.astype(np.int64), rows, 2))
        np.testing.assert_array_equal(ids[:3], uniform(events[:6], rows[:3], 2))
        with self.assertRaises(ValueError):
            uniform(events, rows, count=3)
        with self.assertRaises(ValueError):
            uniform(events, rows[::-1], count=1)

    def test_align_batches_on_raw_events(self) -> None:
        times = np.array([1, 1, 2, 3, 3, 3, 4, 5, 6], np.int32)
        np.testing.assert_array_equal(cutoffs(times, 2, 2), [2, 2, 2, 2, 4, 4, 6])
        with self.assertRaises(ValueError):
            cutoffs(times, 1, 3)

    def test_new_model_replay_matches_independent_original_kernels(self) -> None:
        e = np.array(
            [[0, 1, 1], [0, 1, 1], [1, 0, 1], [0, 2, 2], [1, 2, 2], [2, 0, 3], [2, 1, 4]], np.int32
        )
        rows = np.arange(3, len(e), dtype=np.int64)
        ids = np.tile(np.arange(101, dtype=np.int32) % 3, (len(rows), 1))
        ids[:, 0] = e[rows, 1]
        x, raw = previous_replay(e, rows, ids, 3)
        output = np.empty((*ids.shape, 144), np.float16)
        replay(e, np.ones(len(e), np.float32), 3, rows, ids, output, 1)
        np.testing.assert_array_equal(output[..., :128], x)
        np.testing.assert_array_equal(output[..., 128:], raw.sum(-2))


class TaobaoTests(unittest.TestCase):
    def test_both_cutoffs_and_extreme_exponent_match_snapshots(self) -> None:
        e = np.array(
            [
                [5, 1, 1],
                [6, 2, 1],
                [5, 1, 2],
                [6, 1, 3],
                [7, 2, 3],
                [6, 2, 4],
                [6, 1, 4],
                [7, 3, 5],
                [7, 3, 6],
                [5, 2, 7],
                [8, 2, 7],
                [6, 2, 8],
            ],
            np.int32,
        )
        ids = np.tile(np.array([1, 2, 3, 2, 4], np.int32), (7, 1))
        for tail in (False, True):
            events = e.copy()
            if tail:
                events[-1, 2] = 7000 * 86400
            for start in (5, 9):
                bounds = np.array([5, 9, 12]) if start == 5 else np.array([9, 12])
                strict, batch = predict(events, start, ids[start - 5 :], 3, bounds, 2, tail)
                times = cutoffs(events[:, 2], start, 4)
                for j, r in enumerate(range(start, len(e))):
                    cfg = CONFIGS["Taobao"]
                    want = reference(events, r, ids[r - 5], cfg)
                    np.testing.assert_allclose(strict[j], want, rtol=1e-12, atol=1e-20)
                    stop = np.searchsorted(events[:, 2], times[j])
                    virtual = np.vstack([events[:stop], [*events[r, :2], times[j]]])
                    want = reference(virtual, stop, ids[r - 5, :3], cfg)
                    np.testing.assert_allclose(batch[j], want, rtol=1e-12, atol=1e-20)


class RankTests(unittest.TestCase):
    def test_all_thirteen_midrank_columns_against_torch(self) -> None:
        rng = np.random.default_rng(121)
        shape = (32, 21)
        z = rng.normal(size=shape).astype(np.float32)
        age = rng.random(shape, dtype=np.float32)
        c = rng.random((*shape, 3), dtype=np.float32)
        x = rng.random((*shape, 3))
        x[..., 1] *= x[..., 0]
        x[..., 2] = x[..., 1] ** 2
        x[:2] = 0.0
        for a in (x, age, z, c):
            a[:, 1] = a[:, 0]
        data = correction.panel(*map(torch.from_numpy, (x, z, age)))

        def coeff(fields: tuple[str, ...]) -> dict:
            return {"coef": {key: rng.normal() for key in fields}}

        controls = {key: coeff(fields) for key, fields in counts.ARMS.items()}
        models = {key: coeff(correction.NAMES[:size]) for key, size in correction.SIZES.items()}
        for weight in (0.0, 0.36, 1.0):
            fit = {"fixed": weight, "age": weight, "models": models}
            values = correction.score(data, fit)
            offset = (values["fixed"] + correction.EPS).log()
            for k, v in zip(counts.ARMS, counts.augment(data, torch.from_numpy(c)), strict=True):
                coef = v.new_tensor([controls[k]["coef"][item] for item in counts.ARMS[k]])
                values[k] = offset + v @ coef
            expected = torch.stack([correction.rr(values[k]) for k in KEYS], dim=-1)
            actual = rank(x, age, c, z, *parameters(fit, controls), threads=2)
            np.testing.assert_array_equal(2.0 / actual, expected.numpy())


class ReportTests(unittest.TestCase):
    def test_repeated_and_equal_time_events_cross_a_chunk(self) -> None:
        from round16.report import blocks, totals

        n = 33001
        mult = np.ones(n, dtype=np.int32)
        mult[100] = 4
        rank2 = np.full((n, 5, len(KEYS)), 2, np.uint8)
        rank2[100] = 3
        rank2[-1] = 4
        times = np.repeat([4, 22000, 50000], [10, n - 11, 1])
        mass, counts = totals(rank2, mult, blocks("coin", times), 21)
        np.testing.assert_array_equal(counts, [10, n - 8, 1])
        np.testing.assert_allclose(mass[0, 0], [10, n - 12 + 8 / 3, 0.5])
        self.assertEqual(counts.sum(), mult.sum())
        np.testing.assert_array_equal(blocks("Reddit", times * 1000), blocks("UCI", times))
        rank2[0, 1, 0] = 3
        with self.assertRaises(ValueError):
            totals(rank2, mult, blocks("coin", times), 21)

    def test_nested_panel_shifts_preserve_repeated_events(self) -> None:
        from round16.effects import summarize

        rr = np.array([[1.0, 1.0], [0.5, 1.0], [1.0, 0.5], [1.0, 0.25]])
        times = np.array([10, 10])
        weights = np.array([3, 1])
        data = summarize("coin", rr, times, weights)
        np.testing.assert_array_equal(data["up"], [0, 3, 0, 0])
        np.testing.assert_array_equal(data["down"], [3, 1, 1, 1])
        np.testing.assert_allclose(data["means"], [1, 0.625, 0.875, 0.8125])
        np.testing.assert_allclose(data["draws"][:3].sum(0), data["draws"][3])
        rr[3, 1] = 1
        with self.assertRaises(ValueError):
            summarize("coin", rr, times, weights)
