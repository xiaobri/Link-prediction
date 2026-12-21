import unittest

import numpy as np

from round13.ppr import Config
from round15.audit import reference
from round15.extension import SETTINGS, for_diffusion
from round15.extra_audit import flight_one_hop
from round15.flow import predict
from round15.report import KEYS, aggregate


class ExtensionTests(unittest.TestCase):
    def test_precise_millisecond_time_with_signed_origin(self) -> None:
        events = np.array([[0, 1, 0], [0, 2, 1], [2, 4, 2], [0, 4, 2678390015],
                           [0, 3, 2678390016], [0, 1, 2678390016]], np.int64)
        centered, cfg = for_diffusion("Reddit", events)
        self.assertLess(centered[0, 2], 0)
        self.assertEqual(int(centered[-1, 2]) - int(centered[0, 2]), 2678390016)
        rows = np.array([2, 5], np.int64)
        ids = np.tile(np.arange(5, dtype=np.int32), (2, 1))
        expected = np.stack([reference(events, r, row, cfg) for r, row in zip(rows, ids)])
        np.testing.assert_allclose(predict(centered, rows, ids, cfg), expected, rtol=1e-12)
        with self.assertRaises(ValueError):
            for_diffusion("UCI", events)

    def test_long_range_and_repeated_neighbors(self) -> None:
        if np.finfo(np.longdouble).maxexp < 8000:
            self.skipTest("requires extended exponents")
        t = 7000 * 86400
        e = np.array([[0, 1, 0], [0, 2, t-1], [2, 0, t-1], [0, 1, t]], np.int32)
        ids = np.array([[0, 1, 2, 2]], np.int32)
        for agg in ("last", "sum"):
            cfg = Config(1, .1, 3, agg)
            actual = predict(e, np.array([3], np.int64), ids, cfg)[0]
            np.testing.assert_allclose(actual, reference(e, 3, ids[0], cfg), rtol=1e-12)
            np.testing.assert_allclose(actual[2], actual[3])
            self.assertAlmostEqual(actual[2, 0], actual[2, 1])

    def test_one_hop_self_and_same_time(self) -> None:
        events = np.array([[1, 0, 1], [0, 0, 2], [0, 1, 3], [2, 0, 4], [0, 2, 4]], np.int32)
        ids = np.arange(4, dtype=np.int32)
        np.testing.assert_allclose(flight_one_hop(events, 4, ids),
                                   reference(events, 4, ids, SETTINGS["flight"]))

    def test_paired_constant_gain_and_invalid_ranks(self) -> None:
        values = np.ones((len(KEYS), 5, 3)) * .5
        values[KEYS.index("flow")] = .75
        dates = np.array([0, 0, 1])
        result, _ = aggregate("Flickr", values, dates)
        self.assertEqual(result["blocks"], 2)
        delta = result["contrasts"]["flow-calibration"]
        self.assertEqual(delta, {"mean": .25, "wins": 5, "interval": [.25, .25]})
        values[0, 0, 0] = 0
        with self.assertRaises(ValueError):
            aggregate("Flickr", values, dates)
