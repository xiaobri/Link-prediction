import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from round7.prepare import BUDGET
from round15.small_fit import training
from round16.replay import replay as packed_replay
from round17 import panels


class TrainingPanelTests(unittest.TestCase):
    def test_partition_is_chronological_and_keeps_boundary_ties(self) -> None:
        times = np.arange(100) // 4
        for budget in (20, 100):
            cut, end, fit, cal = panels.split_rows(times, budget, 50)
            self.assertEqual(end, 88)
            self.assertLess(times[cut - 1], times[cut])
            self.assertLess(times[end - 1], times[end])
            self.assertEqual(len(fit), budget)
            self.assertGreaterEqual(fit.min(), cut)
            self.assertLess(fit.max(), end)
            self.assertEqual(len(np.unique(fit)) < len(fit), budget > end - cut)
            np.testing.assert_array_equal(cal, np.arange(end, len(times)))
        for times in (times[::-1], np.ones(30), np.empty(0)):
            with self.assertRaises(ValueError):
                panels.split_rows(times, 10, 10)

    def test_training_matches_old_sampler_on_the_fitting_prefix_only(self) -> None:
        index = np.arange(600)
        events = np.stack((index % 3, index + 3, index // 2), axis=1).astype(np.int32)
        cut, end, fit, cal = panels.split_rows(events[:, 2], 400, 32)
        self.assertEqual(len(cal), 32)
        self.assertTrue(np.all(np.diff(cal) > 0))
        ids = panels.train_ids(events[:end], cut, fit, 100)
        previous, rows, expected = training(events[:end], size=400)
        self.assertEqual(cut, previous)
        np.testing.assert_array_equal(fit, rows)
        np.testing.assert_array_equal(ids, expected)
        self.assertLess(ids.max(), events[end:, 1].min())

    def test_weighted_replay_matches_frozen_encoder_with_20_negatives(self) -> None:
        events = np.array(
            [[0, 1, 1], [2, 1, 1], [0, 2, 2], [0, 2, 2], [2, 1, 3], [0, 2, 4]],
            np.int32,
        )
        weights = np.arange(len(events), dtype=np.float32) - 2
        rows = np.array([2, 2, 3, 4, 5], np.int64)
        ids = np.tile(np.arange(21, dtype=np.int32) % 3, (len(rows), 1))
        ids[:, 0] = events[rows, 1]
        x, paths = panels.replay(events, weights, 2, rows, ids)
        packed = np.empty((*ids.shape, 144), np.float16)
        packed_replay(events, weights, 2, rows, ids, packed, 1)
        np.testing.assert_array_equal(x, packed[..., :128])
        np.testing.assert_array_equal(paths.sum(-2), packed[..., 128:])
        np.testing.assert_array_equal(x[:, 0, 21], [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(x[:, 0, 24], [0, 0, 0, 1, 0])

    def test_calibration_and_future_labels_cannot_change_training(self) -> None:
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ), patch.dict(
            BUDGET, review=48
        ), patch.object(panels, "EXTRA", Path(work)):
            root = Path(work)
            (root / "UCI").mkdir()
            index = np.arange(1000)
            events = np.stack((index % 3, index + 3, index // 2), axis=1).astype(np.int32)
            for label in ("original", "perturbed"):
                np.save(root / "UCI/events.npy", events)
                with patch.object(panels, "OUT", root / label):
                    panels.prepare("UCI", threads=1)
                output = root / label / "UCI"
                meta = json.loads((output / "split.json").read_text())
                end, train = meta["fit_end"], meta["train_end"]
                rows = np.load(output / "cal_rows.npy")
                ids = np.load(output / "cal_ids.npy")
                np.testing.assert_array_equal(rows, np.arange(end, train))
                np.testing.assert_array_equal(ids[:, 0], events[rows, 1])
                for row, negatives in zip(rows, ids[:, 1:], strict=True):
                    self.assertEqual(len(set(negatives)), 100)
                    self.assertTrue(set(negatives).issubset(events[:row - row % 2, 1]))
                events[end:, 1] += 5000
            for key in ("rows", "ids", "x", "paths"):
                a, b = [np.load(root / label / f"UCI/train_{key}.npy")
                        for label in ("original", "perturbed")]
                np.testing.assert_array_equal(a, b)
            changed = np.load(output / "cal_rows.npy", mmap_mode="r+")
            changed[0] -= 1
            changed.flush()
            with self.assertRaises(ValueError):
                panels.check_files(output, meta)
