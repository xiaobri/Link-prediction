"""Optional CUDA snapshot tests for the two larger TGB-Seq graph panels."""
import os
import unittest

import numpy as np

from round13.ppr import CONFIGS
from round15.audit import reference
from round16.medium import History, predict


class MediumTests(unittest.TestCase):
    def test_invalid_event_order_and_unknown_configuration(self) -> None:
        events = np.array([[2, 0, 1], [3, 1, 0]], np.int32)
        with self.assertRaises(ValueError):
            History("Yelp", events, 4, 1)
        with self.assertRaises(ValueError):
            History("Taobao", events[::-1], 4, 1)

    @unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1", "Requires CUDA and nvcc")
    def test_strict_and_batched_walks_with_repeated_pairs_and_timestamps(self) -> None:
        rng = np.random.default_rng(161)
        for name in ("Yelp", "WikiLink"):
            with self.subTest(name=name):
                # Repeated edges, duplicate candidates and long adjacency rows.
                left = 400 if name == "Yelp" else 0
                data = [[left, v, 0] for v in range(400)]
                data += [[left+2, 1, 0], [left+2, 1, 1], [left+2, 1, 1]]
                data += [[left+k%3, k%7, 3 + k//7] for k in range(321)]
                events = np.array(data, np.int32)
                events[:, 2] *= 86400
                rows = np.arange(401, len(events), dtype=np.int64)
                ids = rng.integers(0, 400, (len(rows), 17), dtype=np.int32)
                ids[:, :3] = [1, 1, 0]
                ids[:, 3] = events[rows, 1]
                cfg = CONFIGS[name]
                strict = predict(name, events, rows, ids)
                np.testing.assert_array_equal(strict[:, 0], strict[:, 1])
                cut = events[rows, 2].copy()
                cut[4:100] = cut[4]
                state = History(name, events, int(events.max(axis=0)[:2].max())+1, int(cut.min()))
                try:
                    batched = state.apply(rows, ids, cut)
                    with self.assertRaises(ValueError):
                        state.apply(rows, ids, cut + 86400)
                finally:
                    state.close()
                for k in (0, 2, 4, 11, 38, 78, 250, len(rows)-1):
                    row = rows[k]
                    target = reference(events, row, ids[k], cfg)
                    np.testing.assert_allclose(strict[k], target, rtol=1e-11, atol=1e-30)
                    snapshot = events.copy()
                    snapshot[row, 2] = cut[k]
                    first = np.searchsorted(events[:, 2], cut[k])
                    snapshot[first:row, 2] = cut[k]
                    np.testing.assert_allclose(batched[k], reference(snapshot, row, ids[k], cfg),
                                               rtol=1e-11, atol=1e-30)
