"""Frequency-weighted metrics and paired intervals, preserving event multiplicity."""
import argparse

import numpy as np

from round7.data import SIZES, folder


def interval(delta: np.ndarray, groups: np.ndarray, counts: np.ndarray) -> np.ndarray:
    _, g = np.unique(groups, return_inverse=True)
    n = np.bincount(g, weights=counts)
    numerator = np.bincount(g, weights=counts*delta)
    rng = np.random.default_rng(717)
    est = np.empty(10000)
    # Group sizes differ, so reweight by event count within each draw.
    for i in range(0, len(est), 100):
        ix = rng.integers(len(n), size=(100, len(n)))
        est[i:i+100] = numerator[ix].sum(1)/n[ix].sum(1)
    return np.quantile(est, [.025, .975])


def report(name: str, split: str) -> None:
    root = folder(name)
    events = np.load(root / "events.npy", mmap_mode="r")
    rows = np.load(root / f"{split}_rows.npy")
    mult = np.load(root / f"{split}_mult.npy").astype(np.float64)
    tt = events[rows, 2]
    duration = 21600 if name == "coin" else 86400
    blocks = (tt - tt[0] + (0 if name == "coin" else 43200))//duration
    print(name, split, "distinct", len(rows), "events", int(mult.sum()),
          "time blocks", len(np.unique(blocks)))
    means = {}
    for k in ("base", "temporal"):
        rr = np.stack([np.load(root / f"{k}_{seed}_{split}.npy") for seed in range(5)])
        if rr.shape != (5, len(mult)) or not np.all((rr > 0) & (rr <= 1)):
            raise ValueError("Invalid reciprocal ranks")
        scores = np.average(rr, axis=1, weights=mult)
        means[k] = rr.mean(0)
        print(k, "seeds", scores, "mean", scores.mean(), "sd", scores.std(ddof=1),
              "hits", [float(np.average((rr >= 1/h).mean(0), weights=mult)) for h in (1, 3, 10)])
    delta = means["temporal"]-means["base"]
    print("gain", np.average(delta, weights=mult), "95% time interval", interval(delta, blocks, mult))
    x = np.load(root / f"{split}_x.npy", mmap_mode="r")
    seen = x[:, 0, 21].astype(bool)
    for status in (True, False):
        w = mult * (seen == status)
        print("repeat" if status else "first", int(w.sum()),
              {k: float(np.average(v, weights=w)) for k, v in means.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=SIZES)
    p.add_argument("splits", nargs="+", choices=["val", "test"])
    args = p.parse_args()
    for panel in args.splits:
        report(args.name, panel)
