import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from round13.ppr import CONFIGS
from round15 import age, flow, long
from round15.audit import reference
from round15.extension import SETTINGS, for_diffusion
from round16.protocol import uniform
from round17.flow import compute, run
from round17.panels import NEGATIVE_SEED, split_rows


class CalibrationFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events = np.array(
            [[0, 1, 0], [1, 0, 3], [1, 2, 4], [2, 2, 4],
             [0, 3, 5], [0, 2, 5], [0, 2, 6], [2, 3, 8]],
            dtype=np.int32,
        )
        self.rows = np.array([5, 6], dtype=np.int64)
        self.ids = np.tile(np.arange(101, dtype=np.int32), (2, 1))
        self.ids[:, [0, 2]] = self.ids[:, [2, 0]]

    def check_graph(self, name: str) -> None:
        events = self.events
        if name == "Reddit":
            # Distinct events within one second, beyond the int32 time range.
            events = events.astype(np.int64)
            events[:, 2] += 1_500_000_000_000
        cfg = CONFIGS[name] if name in flow.GRAPHS else for_diffusion(name, events)[1]
        values, ages = compute(name, events, self.rows, self.ids, 2)
        self.assertEqual(values.dtype, np.float64)
        self.assertEqual(ages.dtype, np.float32)
        expected = np.stack(
            [reference(events, r, ids, cfg) for r, ids in zip(self.rows, self.ids, strict=True)]
        )
        np.testing.assert_allclose(values, expected, atol=1e-24, rtol=1e-12)
        np.testing.assert_array_equal(ages, age.weights(events, self.rows, self.ids))
        # Node 3 is unseen at the first query, then visible a single tick later.
        self.assertEqual(values[0, 3, 0], 0.)
        self.assertGreater(values[1, 3, 0], 0.)
        self.assertGreater(ages[1, 3], ages[0, 3])

    def test_cpu_graphs_match_independent_snapshots(self) -> None:
        for name in flow.GRAPHS + tuple(SETTINGS):
            if name not in long.CONFIGS:
                with self.subTest(name=name):
                    self.check_graph(name)

    @unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1", "Requires CUDA and nvcc")
    def test_long_walks_match_independent_snapshots(self) -> None:
        for name in long.CONFIGS:
            with self.subTest(name=name):
                self.check_graph(name)

    def test_same_time_and_later_edges_have_no_effect(self) -> None:
        other = self.events.copy()
        other[[4, 6, 7], :2] = [[0, 2], [1, 3], [1, 3]]
        base = compute("GoogleLocal", self.events, self.rows[:1], self.ids[:1], 1)
        changed = compute("GoogleLocal", other, self.rows[:1], self.ids[:1], 1)
        for a, b in zip(base, changed, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_invalid_rows_or_labels_rejected(self) -> None:
        for rows in (self.rows[::-1], np.array([6, 6]), np.array([5, len(self.events)])):
            with self.assertRaises(ValueError):
                compute("UCI", self.events, rows, self.ids, 1)
        with self.assertRaises(ValueError):
            compute("UCI", self.events, self.rows, self.ids[:, 1:], 1)

    def test_parallel_replay_and_split_fingerprints(self) -> None:
        times = np.arange(160, dtype=np.int32)
        events = np.column_stack((times % 5, times, times))
        _, _, _, rows = split_rows(times, 512, 4096)
        candidates = uniform(events, rows, seed=NEGATIVE_SEED)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("round17.flow.OUT", Path(tmp)),
            patch("round17.panels.training_stream", return_value=events),
        ):
            run("UCI", 1)
            dest = Path(tmp) / "UCI"
            self.assertTrue((dest / "cal_flow.npy").is_file())
            self.assertTrue((dest / "cal_age.npy").is_file())
            self.assertFalse((dest / "cal_rows.npy").exists())

            # Simulate concurrent completion of a replay with the full fit budget.
            np.save(dest / "cal_rows.npy", rows)
            np.save(dest / "cal_ids.npy", candidates)
            manifest = json.loads((dest / "cal_flow.json").read_text())
            (dest / "split.json").write_text(json.dumps(dict(manifest, train_rows=512)))
            with patch("round17.flow.compute", side_effect=AssertionError("Unexpected recompute")):
                run("UCI", 1)
            candidates[0, 1:3] = candidates[0, 1:3][::-1]
            np.save(dest / "cal_ids.npy", candidates)
            with self.assertRaisesRegex(ValueError, "Calibration inputs differ"):
                run("UCI", 1)
