import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from round7.report import interval
from round10 import report


class ReportTests(unittest.TestCase):
    def test_support_includes_extra_records_on_negatives(self) -> None:
        x = np.zeros((5, 21, 64), np.float16)
        x[:, 0, 21:23] = [[0, 0], [1, 0], [0, 1], [1, 1], [0, 0]]
        p = np.zeros((5, 21, 8, 16), np.uint8)
        p[1, 0, :1, 0] = 255
        p[2, 0, :4, 0] = 255
        p[3, 0, :5, 0] = 255
        p[4, 20, :, 0] = 255
        with patch.object(np, "load", side_effect=[x, p]):
            masks = report.groups("flight", "test", 5)
        np.testing.assert_array_equal(masks["first"], [1, 0, 1, 0, 1])
        np.testing.assert_array_equal(masks["neither"], [1, 0, 0, 0, 1])
        np.testing.assert_array_equal(masks["positive>4"], [0, 0, 0, 1, 0])
        np.testing.assert_array_equal(masks["any>4"], [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(masks["max0-1"], [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(masks["max2-4"], [0, 0, 1, 0, 0])
        np.testing.assert_array_equal(masks["all<=4"], ~masks["any>4"])

    def test_reject_invalid_record_panel(self) -> None:
        p = np.zeros((1, 2, 8, 16), np.uint8)
        for flag in (1, 255):
            p[0, 1, 2, 0] = flag
            with self.assertRaises(ValueError):
                report.support(p, 1, 2)
        with self.assertRaises(ValueError):
            report.support(p[:, :, :4], 1, 2)

    def test_paired_draws_match_earlier_intervals(self) -> None:
        means = np.array([[1., .5, .25, .1], [.5, 1., .2, .5], [1., .5, .2, .5]])
        blocks = np.array([2, 2, 5, 12])
        mult = np.array([5., 1., 3., 2.])
        draws = report.bootstrap(means, blocks, mult, np.random.default_rng(717))
        for (i, j), samples in zip(report.PAIRS, draws, strict=True):
            expected = interval(means[i] - means[j], blocks, mult)
            np.testing.assert_allclose(np.quantile(samples, [.025, .975]), expected)
        np.testing.assert_allclose(draws[0] + draws[2], draws[1], atol=1e-12)

    def test_transfer_never_reads_joint_predictions_or_target_validation(self) -> None:
        joint = report.rank_file("coin", "joint", "paths", 0, "test")
        transfer = report.rank_file("coin", "transfer", "paths", 0, "test")
        self.assertEqual(joint.name, "paths_0_test.npy")
        self.assertEqual(transfer.name, "transfer_paths_0_test.npy")
        self.assertNotEqual(joint.parent, transfer.parent)
        with self.assertRaises(ValueError):
            report.macro_report("transfer", "val")

    def test_event_weighted_seed_scores_hits_and_empty_groups(self) -> None:
        ranks = [np.array([1., .25]), np.array([.5, 1.]), np.array([.25, .25])]
        files = [rr for rr in ranks for _ in report.SEEDS["transfer"]]
        calendar = (np.array([0, 0]), np.array([3., 1.]))
        groups = {"all": np.ones(2, bool), "repeat": np.zeros(2, bool)}
        with (patch.object(report, "calendar", return_value=calendar),
              patch.object(report, "groups", return_value=groups),
              patch.object(np, "load", side_effect=files),
              contextlib.redirect_stdout(io.StringIO())):
            scores, hits, draws = report.report("coin", "transfer", "test")
        np.testing.assert_allclose(scores, np.repeat([[.8125], [.625], [.25]], 3, axis=1))
        np.testing.assert_allclose(hits[0], np.tile([.75, .75, 1.], (3, 1)))
        np.testing.assert_allclose(draws[1], .25 - .8125)

    def test_macro_averages_graphs_within_each_seed_and_draw(self) -> None:
        scores = np.arange(9).reshape(3, 3) / 10
        hits, draws = np.ones((3, 3, 3)), np.ones((3, 10000))
        results = [(scores * k, hits * k, draws * k) for k in (1., .5, 0.)]
        with (patch.object(report, "report", side_effect=results),
              patch.object(report, "summarize") as summary,
              contextlib.redirect_stdout(io.StringIO())):
            report.macro_report("transfer", "test", overall_only=True)
        for values, expected in zip(summary.call_args.args, (scores, hits, draws), strict=True):
            np.testing.assert_allclose(values, .5 * expected)


if __name__ == "__main__":
    unittest.main()
