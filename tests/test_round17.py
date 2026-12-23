"""Round 17 training boundary, unchanged architecture, calibration and ranking contracts."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from round13.train import model_for
from round15 import correction
from round16 import rank as native
from round17 import METHODS, calibrate, groups, rank, train


class Round17Tests(unittest.TestCase):
    def test_repeat_is_directed_and_time_strict(self) -> None:
        events = np.array([[5, 6, 0], [5, 6, 0], [6, 5, 1], [5, 6, 2],
                           [5, 7, 2], [5, 7, 2], [5, 7, 3]], np.int64)
        events[:, 2] += 1_500_000_000_000
        rows = np.array([1, 0, 2, 3, 5, 4, 6])
        np.testing.assert_array_equal(groups.repeated(events, rows), [0, 0, 0, 1, 0, 0, 1])
        with self.assertRaises(ValueError):
            groups.repeated(events[::-1], rows)

    def test_train_only_calibration_manifest(self) -> None:
        split = dict(name="UCI", version=17, train_end=900, fit_end=808, cal_rows=92,
                     cal_negatives=100, cal_negative_seed=1702, stream_sha256="x",
                     cal_rows_sha256="a", cal_ids_sha256="b", fit_last_time=4,
                     cal_first_time=5, train_last_time=9)
        calibrate.verify_inputs(split, split)
        for change in (dict(cal_ids_sha256="c"), dict(fit_end=810), dict(version=16)):
            with self.assertRaises(ValueError):
                calibrate.verify_inputs(split, {**split, **change})
        with self.assertRaises(ValueError):
            calibrate.verify_inputs(dict(split, cal_first_time=4), split)

    def test_only_own_seed_and_split_can_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(train, "OUT", Path(tmp)):
            root = Path(tmp) / "UCI"
            root.mkdir()
            meta = train.metadata("UCI", 0, {"fit_end": 100})
            self.assertEqual((meta["decay_after"], meta["updates"]), (2304, 3072))
            net = model_for("sum8")
            ckpt = dict(model=net.state_dict(), meta=meta, mean=torch.zeros(128),
                        scale=torch.ones(128), steps=(2304, 3072))
            torch.save(ckpt, train.checkpoint("UCI", 0))
            restored, _, _ = train.restore(meta, "cpu")
            self.assertFalse(restored.training)
            self.assertEqual(restored.mode, "sum8")
            for v, r in zip(net.parameters(), restored.parameters(), strict=True):
                torch.testing.assert_close(v, r)
            with self.assertRaises(ValueError):
                train.restore(dict(meta, split={"fit_end": 101}), "cpu")
            torch.save(dict(ckpt, steps=(2304, 3071)), train.checkpoint("UCI", 0))
            with self.assertRaises(ValueError):
                train.restore(meta, "cpu")

    def test_frozen_four_way_scorer_handles_ties_and_zero_mass(self) -> None:
        self.assertEqual(METHODS, ("ppr", "sum8", "fixed", "flow_counts"))
        rng = np.random.default_rng(171)
        shape = (48, 21)
        z = rng.standard_normal(shape).astype(np.float32)
        p = rng.random(shape) / 50
        p[:2] = 0
        flow = np.stack((p, p * .6, p ** 2 * .52), axis=-1)
        a = rng.random(shape).astype(np.float32)
        c = rng.random((*shape, 3)).astype(np.float32)
        for field in (flow, a, c, z):
            field[0, 1:] = field[0, 0]
        panel = correction.panel(*map(torch.from_numpy, (flow, z, a)))
        trained = calibrate.fit(panel, torch.from_numpy(c))
        self.assertEqual(trained["fixed"], correction.select_weight(panel, False))
        self.assertEqual(len(trained["flow_counts"]["coef"]), 25)
        for w in (0., trained["fixed"], 1.):
            fit = dict(trained, fixed=w)
            ranks = native.rank(flow, a, c, z, *rank.parameters(fit), 1)[:, rank.COLUMNS]
            rank.verify(flow, a, c, z, fit, ranks)
            np.testing.assert_array_equal(ranks[0], [22, 22, 22, 22])
            self.assertEqual(ranks[1, 1], ranks[1, 2])
        with self.assertRaises(ValueError):
            rank.parameters(dict(trained, fixed=.123))
        with self.assertRaises(ValueError):
            rank.parameters(dict(trained, flow_counts={"coef": {}}))

    def test_selection_preserves_shared_positive_and_width(self) -> None:
        joint = np.arange(242).reshape(2, 121)
        np.testing.assert_array_equal(rank.select(joint, "original", 21), joint[:, :21])
        new = rank.select(joint, "uniform", 21)
        self.assertEqual(new.shape, (2, 101))
        np.testing.assert_array_equal(new[:, 0], joint[:, 0])
        np.testing.assert_array_equal(new[:, 1:], joint[:, 21:])
