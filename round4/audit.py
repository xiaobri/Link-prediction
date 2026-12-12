"""Independent candidate, time, and density checks against event rows."""
import argparse
import json

import numpy as np
import pandas as pd

from round4.config import NAMES, EXTERNAL, ROOT, TEST, PURE
from round4.prepare import read_events


def audit(name: str) -> list[dict]:
    folder = ROOT / name
    meta = json.loads((folder / "replay.json").read_text())
    cuts = np.asarray(meta["cuts"])
    e = read_events(name)
    e = e[e[:, 2] <= cuts[-1]]
    assert len(e) == meta["events"]
    if name in EXTERNAL:
        np.testing.assert_array_equal(e, np.load(folder / "events.npy"))
    width = int(e[:, :2].max()) + 1
    stride = len(e) + 1
    assert int(e[-1, 2] + 1) * width**2 < 2**63
    truth = np.unique((e[:, 2].astype(np.int64) * width + e[:, 0]) * width + e[:, 1])
    timeline = np.sort(e[:, 1].astype(np.int64) * stride + np.arange(len(e)))
    first = np.full(width, len(e), np.int64)
    np.minimum.at(first, e[:, 1], np.arange(len(e)))
    arrivals = np.sort(first[first < len(e)])
    stats = []
    panels = ["train", "cal_hidden", "cal_neighbors", *TEST]
    if name in EXTERNAL:
        panels.append("catalog")
    common = {}
    for label in panels:
        x = np.load(folder / (label + ".npy"), mmap_mode="r")
        with np.load(folder / (label + ".npz")) as data:
            rows, src, ts, v = (data[k] for k in ["rows", "u", "t", "v"])
            if label not in ("catalog", "sqrt", "neighbors", "cal_neighbors"):
                w = data["weights"]
                np.testing.assert_allclose(w.sum(1), 1, atol=1.e-6)
                if label == "hidden":
                    assert ((w > 0) & (w < 1)).all()
                if label in PURE:
                    assert (w[:, PURE.index(label)] == 1).all()
                if label == "train":
                    np.testing.assert_array_equal(w.sum(0), [4096]*3)
        assert np.array_equal(e[rows, :3], np.column_stack([src, v[:, 0], ts]))
        assert np.all(np.diff(rows) > 0)
        if label == "train":
            assert ts.max() <= cuts[0]
            key = "train"
        elif label.startswith("cal_"):
            assert cuts[0] < ts.min() and ts.max() <= cuts[1]
            key = "val"
        else:
            assert cuts[1] < ts.min() and ts.max() <= cuts[-1]
            key = "test"
        if key in common:
            np.testing.assert_array_equal(rows, common[key][0])
            np.testing.assert_array_equal(x[:, 0], common[key][1])
        else:
            common[key] = rows, x[:, 0].copy()
        valid = v != 0
        if label != "catalog":
            assert valid.all()
        end = np.searchsorted(e[:, 2], ts)
        start = end - np.maximum(1, end // 20)
        m = np.searchsorted(arrivals, end)
        if label != "catalog":
            np.testing.assert_array_equal(m, np.load(folder / (label + "_support.npy")))
        ordered = np.sort(v, axis=1)
        assert not ((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] != 0)).any()
        assert not (src[:, None] == v).any()
        assert ((first[v] < end[:, None]) | ~valid).all()
        base = (ts.astype(np.int64) * width + src) * width
        neg = (base[:, None] + v[:, 1:])[valid[:, 1:]]
        index = np.searchsorted(truth, neg).clip(max=len(truth)-1)
        assert not (truth[index] == neg).any()
        if label == "catalog":
            cardinality = []
            for t, u, h, size in zip(ts, src, end, m):
                block = e[h:np.searchsorted(e[:, 2], t, side="right")]
                pos = np.unique(block[block[:, 0] == u, 1])
                cardinality.append(size - (first[pos] < h).sum() + 1)
            np.testing.assert_array_equal(valid.sum(1), cardinality)
        # Recompute frequencies using sorted (destination, event index) pairs.
        # Use all rows in the main test and a systematic subsample in other panels.
        check = slice(None, None, 1 if label == "hidden" else 7)
        dest = v[check].astype(np.int64) * stride
        r = np.searchsorted(timeline, dest + end[check, None])
        count = r - np.searchsorted(timeline, dest)
        recent = r - np.searchsorted(timeline, dest + start[check, None])
        mask = valid[check]
        freq = count * (m[check] / end[check])[:, None]
        short = .1 + .9 * recent * (m[check] / (end[check] - start[check]))[:, None]
        np.testing.assert_allclose(x[check, :, 18][mask], np.log1p(count[mask]), atol=2.e-6)
        np.testing.assert_allclose(x[check, :, 34][mask], np.log(freq[mask]), atol=2.e-6)
        np.testing.assert_allclose(x[check, :, 35][mask], np.log(short[mask]), atol=2.e-6)
        if label == "hidden":
            order = np.argsort(e[:, 0], kind="stable")
            offsets = np.r_[0, np.cumsum(np.bincount(e[:, 0], minlength=width))]
            for i in range(len(rows)):
                u = src[i]
                ix = order[offsets[u]:offsets[u+1]]
                old = e[ix[:np.searchsorted(ix, end[i])], 1]
                assert np.isclose(x[i, 0, 36], np.log1p(len(np.unique(old))))
                expected = v[i] == (old[-1] if len(old) else -1)
                np.testing.assert_array_equal(x[i, :, 38], expected)
                occurrences = np.flatnonzero(old == v[i, 0])
                assert np.isclose(x[i, 0, 0], np.log1p(len(occurrences)))
                if len(occurrences):
                    assert np.isclose(x[i, 0, 40], np.log1p(len(old)-1-occurrences[-1]))
        stats.append(dict(dataset=name, panel=label, n=len(ts), sources=len(np.unique(src)),
                          negatives=len(neg), densities_checked=int(mask.sum()), time_min=ts.min(),
                          time_max=ts.max(), collisions=0, duplicates=0, unseen=0, checks="pass"))
    pd.DataFrame(stats).to_csv(folder / "checks.csv", index=False)
    print(name, "verified", len(stats), "panels")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=NAMES)
    for dataset in parser.parse_args().names:
        audit(dataset)
