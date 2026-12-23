import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from round10.stability import crossed
from round17 import report


def find(rows: list[dict], **match: object) -> dict:
    row, = [row for row in rows if all(row[key] == v for key, v in match.items())]
    return row


class ReportTests(unittest.TestCase):
    def test_groups_preserve_multiplicity_across_chunks_and_drop_empty_blocks(self) -> None:
        n = 32772
        ranks = np.full((n, 5, 4), 2, np.uint8)
        ranks[32767:32769] = 3
        ranks[-1, 3, 2] = 21
        mult = np.ones(n, np.int32)
        mult[32767:32769] = [4, 5]
        dates = np.repeat([0, 1, 5], [4, n - 5, 1])
        repeat = np.zeros(n, bool)
        repeat[32767:32769] = True
        result = report.totals(ranks, mult, dates, repeat, 21)
        for group, mask in (("all", np.ones(n, bool)), ("first", ~repeat), ("repeat", repeat)):
            counts, mass, _ = result.select(group)
            events = np.repeat(np.arange(n)[mask], mult[mask])
            days, weights = np.unique(dates[events], return_counts=True)
            np.testing.assert_array_equal(counts, weights)
            for block, day in enumerate(days):
                sample = ranks[events[dates[events] == day]]
                for m, values in enumerate((2 / sample, sample == 2, sample <= 20)):
                    np.testing.assert_allclose(mass[block, m], values.sum(0).T)

    def test_strict_top_one_ties_and_conditional_denominators(self) -> None:
        # Tied best (rank 1.5) is outside strict top one. An improvement from
        # rank 3 to 2 also counts as a rank gain without correcting a top-one error.
        ranks = np.repeat(np.array([[3, 2, 3, 2], [2, 3, 2, 2], [6, 4, 6, 2], [2, 2, 2, 2]],
                                   np.uint8)[:, None], 5, axis=1)
        ranks[0, 4, 1] = 3
        mult = np.array([5, 3, 4, 1])
        t = report.totals(ranks, mult, np.zeros(4), np.array([True, False, True, False]), 101)
        d, c, rows = report.tables("uniform", {"UCI": t})
        root = dict(graph="UCI", method="sum8")
        changes = find(rows, **root, group="all", seed=0)
        self.assertEqual(changes["corrected"], 5)
        self.assertEqual(changes["broken"], 3)
        self.assertEqual(changes["net"], 2)
        self.assertEqual(changes["corrected_rate"], 5 / 9)
        self.assertEqual(changes["broken_rate"], 3 / 4)
        self.assertEqual(changes["improved"], 9)
        self.assertEqual(changes["worsened"], 3)
        self.assertEqual(changes["same"], 1)
        self.assertEqual(find(rows, **root, group="all", seed="mean")["corrected"], 4)
        self.assertEqual(find(rows, **root, group="first", seed=0)["corrected_rate"], "")
        self.assertEqual(find(rows, **root, group="repeat", seed=0)["broken_rate"], "")
        scores = find(d, **root, group="all", metric="hits1")
        self.assertAlmostEqual(scores["mean"], 5 / 13)
        self.assertAlmostEqual(scores["sd"], np.std([6, 6, 6, 6, 1], ddof=1) / 13)
        same = find(c, graph="UCI", group="all", metric="mrr", comparison="fixed-ppr")
        self.assertEqual((same["delta"], same["low"], same["high"]), (0, 0, 0))
        self.assertEqual(same["blocks"], 1)

    def test_paired_draws_equal_round16_over_all_metrics_and_pairs(self) -> None:
        rng = np.random.default_rng(79)
        n = 30
        ranks = rng.integers(2, 43, size=(n, 5, 4), dtype=np.uint8)
        ranks[:, :, 0] = ranks[:, :1, 0]
        mult = rng.integers(1, 10, size=n)
        dates = np.repeat([0, 1, 5, 9], [20, 3, 5, 2])
        t = report.totals(ranks, mult, dates, np.arange(n) % 2 == 0, 21)
        graph = (*report.GRAPHS, *report.NAMES).index("coin")
        seeds = np.random.default_rng(1717 + graph).integers(5, size=(report.DRAWS, 5))
        for group in report.GROUPS:
            counts, mass, _ = t.select(group)
            draws = report.paired_draws("coin", mass, counts)
            for m in range(len(report.METRICS)):
                totals = np.stack([(mass[:, m, i] - mass[:, m, j]).T for i, j in report.PAIRS])
                old = crossed(totals, counts, seeds, np.random.default_rng(717 + graph))
                np.testing.assert_allclose(draws[m], old, atol=1e-14, rtol=1e-14)

    def test_macro_scores_are_equal_graph_counts_are_pooled_and_empty_groups_are_blank(self) -> None:
        a = np.full((1, 5, 4), 2, np.uint8)
        b = a.copy()
        b[:, :, 0] = 4
        x = report.totals(a, np.array([1]), np.array([0]), np.array([True]), 21)
        y = report.totals(b, np.array([19]), np.array([1]), np.array([False]), 21)
        d, c, rows = report.tables("original", {"UCI": x, "Taobao": y})
        ppr = dict(metric="mrr", method="ppr")
        self.assertEqual(find(d, **ppr, graph="all14", group="all")["mean"], .75)
        self.assertEqual(find(d, **ppr, graph="without_taobao", group="all")["mean"], 1)
        self.assertEqual(find(d, **ppr, graph="UCI", group="first")["mean"], "")
        self.assertEqual(find(d, **ppr, graph="all14", group="first")["graphs"], 1)
        self.assertEqual(find(d, **ppr, graph="all14", group="first")["mean"], .5)
        contrast = find(c, graph="all14", group="all", metric="mrr", comparison="flow_counts-ppr")
        self.assertEqual((contrast["delta"], contrast["low"], contrast["high"]), (.25, .25, .25))
        pooled = find(rows, graph="all14", group="all", method="sum8", seed="mean")
        self.assertEqual((pooled["events"], pooled["corrected"], pooled["broken"]), (20, 19, 0))

    def test_rank_bounds_seed_invariance_and_mask_alignment(self) -> None:
        ranks = np.full((2, 5, 4), 2, np.uint8)
        mult, dates, repeat = np.ones(2, np.int32), np.array([0, 1]), np.array([False, True])
        for col, value in ((0, 4), (1, 1), (3, 43)):
            invalid = ranks.copy()
            invalid[1, 1, col] = value
            with self.assertRaises(ValueError):
                report.totals(invalid, mult, dates, repeat, 21)
        for mask in (repeat[:1], repeat.astype(np.int32)):
            with self.assertRaises(ValueError):
                report.totals(ranks, mult, dates, mask, 21)

    def test_csv_export_checks_ppr_against_the_frozen_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "old", Path(tmp) / "new"
            for out in (old, new):
                (out / "UCI").mkdir(parents=True)
            ranks = np.full((3, 5, 4), 2, np.uint8)
            np.save(new / "UCI/repeat.npy", np.array([True, False, True]))
            for mode in report.MODES:
                np.save(new / f"UCI/{mode}_rank2.npy", ranks)
                np.save(old / f"UCI/{mode}_rank2.npy", np.full((3, 5, 13), 2, np.uint8))
            inputs = (np.zeros((3, 3)), np.arange(3), np.zeros((3, 101)), np.array([2, 3, 1]))
            with (patch.object(report, "PREVIOUS", old), patch.object(report, "OUT", new),
                  patch.object(report, "PUBLISHED", {"UCI": 1}),
                  patch.object(report, "load", return_value=inputs)):
                report.result("UCI")
                report.export()
                with (new / "corrections.csv").open() as stream:
                    result = find(list(csv.DictReader(stream)), graph="UCI", panel="original",
                                  group="repeat", method="fixed", seed="mean")
                    self.assertEqual(result["events"], "3")
                ranks[0, :, 0] = 3
                np.save(new / "UCI/original_rank2.npy", ranks)
                with self.assertRaises(AssertionError):
                    report.result("UCI")
