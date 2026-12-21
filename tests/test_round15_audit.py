from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from round13.ppr import CONFIGS, Config, reciprocal
from round15.audit import audit, check_moments, reference
from round15.flow import predict


def dense(events: np.ndarray, row: int, ids: np.ndarray, cfg: Config) -> np.ndarray:
    """Event-by-event dense transition matrix on six nodes."""
    source, _, now = events[row]
    a = np.zeros((6, 6))
    for u, v, time in events:
        if time >= now or u == v:
            continue
        w = 1. if cfg.half_life_days is None else 2. ** ((time-now)/(cfg.half_life_days*86400))
        a[u, v] = a[v, u] = w if cfg.aggregate == "last" else a[u, v]+w
    degree = a.sum(1, keepdims=True)
    trans = a / np.where(degree > 0, degree, 1.)
    seed = np.eye(6)[source]
    p = seed
    for _ in range(cfg.steps):
        incoming = (1-cfg.restart) * p[:, None] * trans
        p = incoming.sum(0) + cfg.restart * seed
    return np.column_stack((p, incoming.max(0), (incoming ** 2).sum(0)))[ids]


class FlowAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events = np.array([[0, 1, 1], [1, 0, 2], [0, 0, 2], [0, 2, 3],
                                [2, 3, 3], [3, 1, 4], [4, 2, 5], [0, 4, 5],
                                [4, 0, 6], [0, 1, 7]], dtype=np.int32)
        self.events[:, 2] *= 86400
        self.ids = np.array([4, 2, 0, 1, 2, 3, 5], np.int32)

    def test_every_prefix_including_ties_and_duplicate_candidates(self) -> None:
        for cfg in CONFIGS.values():
            for row in range(len(self.events)):
                with self.subTest(cfg=cfg, row=row):
                    actual = reference(self.events, row, self.ids, cfg)
                    expected = dense(self.events, row, self.ids, cfg)
                    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)
                    np.testing.assert_array_equal(actual[1], actual[4])
                    check_moments(actual, cfg.restart * (self.ids == self.events[row, 0]))

    def test_native_matches_dense_on_tied_times_and_repeated_edges(self) -> None:
        # Same source and timestamp across queries with different candidate lists.
        extra = np.array([[0, 2, 7], [0, 2, 7], [2, 0, 7], [3, 3, 7],
                          [0, 2, 8], [2, 0, 8], [2, 3, 9]], dtype=np.int32)
        extra[:, 2] *= 86400
        events = np.vstack((self.events, extra))
        rows = np.arange(len(events), dtype=np.int64)
        ids = np.stack([np.roll(self.ids, r) for r in rows])
        for graph in ("Flickr", "YouTube", "GoogleLocal"):
            cfg = CONFIGS[graph]
            expected = np.stack([dense(events, r, ids[r], cfg) for r in rows])
            for threads in (1, 2):
                with self.subTest(graph=graph, threads=threads):
                    actual = predict(events, rows, ids, cfg, threads=threads)
                    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)

    def test_multiple_events_form_one_neighbor_before_squaring(self) -> None:
        events = np.array([[0, 1, 0], [1, 0, 1], [0, 2, 2], [0, 1, 3]], np.int32)
        ids = np.array([0, 1, 2], np.int32)
        values = reference(events, 3, ids, Config(None, .25, 1, "sum"))
        np.testing.assert_allclose(values, [[.25, 0, 0], [.5, .5, .25], [.25, .25, .0625]])
        last = reference(events, 3, ids, Config(None, .25, 1, "last"))
        np.testing.assert_allclose(last[1:], [[.375, .375, .375 ** 2]] * 2)

    def test_restart_is_not_a_neighbor_and_denominator_is_unchanged(self) -> None:
        # The two return paths each carry .125. Restart adds .5 to the source only.
        events = np.array([[0, 1, 1], [0, 2, 2], [0, 3, 3]], np.int32)
        ids = np.array([0, 1, 3], np.int32)
        result = reference(events, 2, ids, Config(None, .5, 2, "sum"))
        np.testing.assert_allclose(result, [[.75, .125, .03125], [.125, .125, .015625],
                                            [0., 0., 0.]])
        self.assertEqual(result[0, 0] - result[0, 1], .625)

    @unittest.skipIf(np.finfo(np.longdouble).maxexp <= 8000, "Needs extended exponent range")
    def test_old_edges_do_not_underflow_in_transition(self) -> None:
        events = np.array([[0, 1, 0], [0, 2, 86400], [0, 3, 7000*86400]], np.int32)
        result = reference(events, 2, np.array([1, 2]), Config(1, 0., 1, "last"))
        np.testing.assert_allclose(result, [[1/3, 1/3, 1/9], [2/3, 2/3, 4/9]])

    def test_reject_impossible_moments(self) -> None:
        for triple in ((.5, 0., 0.), (.5, .2, .02), (.5, .2, .12), (.5, .55, .3025),
                       (np.nan, .2, .05), (.5, -.1, .01)):
            with self.assertRaises(ValueError):
                check_moments(np.array([triple]), np.zeros(1))
        with self.assertRaises(ValueError):
            check_moments(np.array([[.7, .4, .16]]), np.array([.5]))

    def test_audit_reads_the_official_test_rows_and_separate_validation_panel(self) -> None:
        root = Path("example")
        data = root / "runs/round7/Flickr"
        out = root / "runs/round15/Flickr"
        files = {data / "events.npy": self.events}
        for split, folder, indices in (("val", out, [0, 3, 5]), ("test", data, [7, 8, 9])):
            rows = np.array(indices, dtype=np.int64)
            ids = np.tile(np.resize(self.ids, 101), (len(rows), 1))
            ids[:, 0] = self.events[rows, 1]
            flow = np.stack([dense(self.events, r, c, CONFIGS["Flickr"])
                             for r, c in zip(rows, ids, strict=True)])
            files[folder / f"{split}_rows.npy"] = rows
            files[folder / f"{split}_ids.npy"] = ids
            files[out / f"{split}_flow.npy"] = flow
            prior = root / "runs/round13/ppr/Flickr"
            files[prior / "test_scores.npy"] = flow[..., 0].copy()
            files[prior / "test_rr.npy"] = reciprocal(flow[..., 0])
            with patch("round15.audit.np.load", side_effect=lambda path, **kw: files[path]), \
                    patch.object(Path, "exists", return_value=True), patch("builtins.print"):
                audit(root, "Flickr", split)
                if split == "test":
                    files[prior / "test_rr.npy"][1] = 0.
                    with self.assertRaises(AssertionError):
                        audit(root, "Flickr", split)
                    files[prior / "test_rr.npy"] = reciprocal(flow[..., 0])
                # Still meets moment bounds, but disagrees with the snapshot.
                flow[1] *= .5
                flow[1, :, 2] *= .5
                flow[1, ids[1] == self.events[rows[1], 0], 0] += CONFIGS["Flickr"].restart / 2
                with self.assertRaises(AssertionError):
                    audit(root, "Flickr", split)
