"""Protect the exported summaries from stale or mismatched intermediate scores."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from round15 import correction
from round17 import calibrate, package


class ResultAuditTests(unittest.TestCase):
    def test_recompute_calibration_loss_and_weight(self) -> None:
        rng = np.random.default_rng(17)
        logits = rng.standard_normal((40, 101)).astype(np.float32)
        age = rng.random(logits.shape, dtype=np.float32)
        counts = rng.random((*logits.shape, 3), dtype=np.float32)
        mass = rng.random(logits.shape) / 100
        flow = np.stack((mass, .5 * mass, .5 * mass ** 2), -1)
        panel = correction.panel(*map(torch.from_numpy, (flow, logits, age)))
        model = calibrate.fit(panel, torch.from_numpy(counts))
        model["split"] = dict(cal_rows=len(mass))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name, values in (("flow", flow), ("counts", counts), ("age", age),
                                 ("logits_0", logits)):
                np.save(root / f"cal_{name}.npy", values)
            package.check_calibration(root, 0, model)
            with self.assertRaises(ValueError):
                package.check_calibration(root, 0, dict(model, fixed=-1))
            model["flow_counts"]["loss"] += 1
            with self.assertRaises(AssertionError):
                package.check_calibration(root, 0, model)

    def test_newer_checkpoint_or_fit_blocks_packaging(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            checkpoint = root / "single_sum8_1.pt"
            fit = root / "fit_1.json"
            for i, path in enumerate((checkpoint, fit, root / "uniform_logits_1.npy",
                                      root / "uniform_rank2.npy"), 1):
                path.touch()
                os.utime(path, (i, i))
            with patch.object(package, "checkpoint", return_value=checkpoint):
                package.check_order(root, "UCI", 1, "uniform")
                os.utime(fit, (5, 5))
                with self.assertRaises(ValueError):
                    package.check_order(root, "UCI", 1, "uniform")
                os.utime(fit, (2, 2))
                os.utime(checkpoint, (5, 5))
                with self.assertRaises(ValueError):
                    package.check_order(root, "UCI", 1, "uniform")
