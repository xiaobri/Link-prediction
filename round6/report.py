"""Report independent runs and paired, seed-averaged block intervals."""
import argparse

import numpy as np

from round6.data import DIGESTS, folder

MODELS = ("transfer", "base", "patterns")


def block_interval(delta: np.ndarray, groups: np.ndarray) -> np.ndarray:
    _, keys = np.unique(groups, return_inverse=True)
    n = np.bincount(keys)
    sums = np.bincount(keys, weights=delta)
    rng = np.random.default_rng(4006)
    estimates = np.empty(10000)
    for start in range(0, len(estimates), 100):
        draws = rng.integers(len(n), size=(100, len(n)))
        estimates[start:start+100] = sums[draws].sum(1)/n[draws].sum(1)
    return np.quantile(estimates, [.025, .975])


def report(name: str, split: str) -> None:
    root = folder(name)
    e = np.load(root / "events.npy")
    rows = np.load(root / f"{split}_rows.npy")
    queries = e[rows]
    x = np.load(root / f"{split}_base.npy", mmap_mode="r")
    f = np.load(root / f"{split}_patterns.npy", mmap_mode="r")
    scores = {}
    print(name, split, len(rows))
    for m in MODELS:
        rr = np.stack([np.load(root / f"{m}_{s}_{split}.npy") for s in range(5)])
        if rr.shape != (5, len(rows)) or not np.all((rr > 0) & (rr <= 1)):
            raise ValueError("Missing or invalid rows")
        means = rr.mean(1)
        scores[m] = rr.mean(0)
        print(m, "seeds", means, "mean", means.mean(), "sd", means.std(ddof=1),
              "H@1,3,10", [float((rr >= 1/k).mean()) for k in (1, 3, 10)])
    # First timestamp of each split anchors the non-overlapping blocks.
    hours = 24 if name == "lastfm" else 6
    blocks = (queries[:, 2]-queries[0, 2]) // (3600*hours)
    print("blocks", len(np.unique(blocks)), "hours", hours)
    for left, right in (("patterns", "base"), ("base", "transfer")):
        delta = scores[left] - scores[right]
        print(left, "-", right, delta.mean(), "time CI", block_interval(delta, blocks),
              "user CI", block_interval(delta, queries[:, 0]))
    # Gap matching uses only history and query time. Repeat status is post-hoc.
    matched = f[:, 0, 37] > 0
    seen = x[:, 0, 26] > 0
    for label, mask in (("near gap", matched), ("no near gap", ~matched),
                        ("repeat", seen), ("new", ~seen)):
        print(label, mask.sum(), [float(v[mask].mean()) for v in scores.values()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=DIGESTS)
    p.add_argument("splits", nargs="+", choices=["val", "test"])
    args = p.parse_args()
    for panel in args.splits:
        report(args.name, panel)
