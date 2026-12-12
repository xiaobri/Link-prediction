"""Evaluate event-weighted R8 ranks against R7 and select one R8 model on validation."""
import argparse

import numpy as np

from round7.data import SIZES, folder as prior
from round7.report import interval
from round8.prepare import folder

SEEDS = range(5)
VARIANTS = ("static", "adaptive")
METHODS = ("R7", *VARIANTS)
PAIRS = (("adaptive", "static"), ("adaptive", "R7"), ("static", "R7"))


def summary(method: str, scores: np.ndarray) -> None:
    print(method, "seeds", scores, "mean", scores.mean(), "sd", scores.std(ddof=1))


def report(name: str, split: str, groups: bool = False) -> dict[str, np.ndarray]:
    old, root = prior(name), folder(name)
    events = np.load(old / "events.npy", mmap_mode="r")
    rows = np.load(old / f"{split}_rows.npy")
    mult = np.load(old / f"{split}_mult.npy").astype(np.float64)
    if (rows.ndim != 1 or not len(rows) or rows.shape != mult.shape
            or rows.min() < 0 or rows.max() >= len(events)
            or not np.all(np.isfinite(mult) & (mult >= 1) & (mult == np.floor(mult)))):
        raise ValueError(f"Invalid rows or multiplicities for {name} {split}")
    tt = events[rows, 2].astype(np.int64)
    if np.any(tt[1:] < tt[:-1]):
        raise ValueError("Query times are out of order")
    duration = 21600 if name == "coin" else 86400
    blocks = (tt - tt[0] + (0 if name == "coin" else 43200)) // duration
    print(name, split, "distinct", len(rows), "events", int(mult.sum()),
          "time blocks", len(np.unique(blocks)))

    scores, means = {}, {}
    for method in METHODS:
        path, prefix = (old, "temporal") if method == "R7" else (root, method)
        ranks = np.stack([np.load(path / f"{prefix}_{seed}_{split}.npy") for seed in SEEDS])
        if ranks.shape != (len(SEEDS), len(mult)) or not np.all((ranks > 0) & (ranks <= 1)):
            raise ValueError(f"Invalid reciprocal ranks for {name} {split} {method}")
        scores[method] = np.average(ranks, axis=1, weights=mult)
        means[method] = ranks.mean(axis=0, dtype=np.float64)
        summary(method, scores[method])
        print(method, "hits@1/3/10",
              [float(np.average((ranks >= 1/h).mean(axis=0), weights=mult)) for h in (1, 3, 10)])

    for a, b in PAIRS:
        delta = means[a] - means[b]
        print(f"{a}-{b}", "gain", np.average(delta, weights=mult),
              "95% time interval", interval(delta, blocks, mult))

    # Reading a strided column touches most pages of the full feature cache.
    if groups:
        x = np.load(root / f"{split}_x.npy", mmap_mode="r")
        seen = x[:, 0, 21].astype(bool)
        for label, mask in (("repeat", seen), ("first", ~seen)):
            w = mult * mask
            count = int(w.sum())
            values = {k: float(np.average(v, weights=w)) for k, v in means.items()} if count else {}
            print(label, count, values)
    return scores


def macro_report(split: str, groups: bool = False) -> dict[str, np.ndarray]:
    # Average graphs equally within each seed before computing sample SD.
    results = [report(name, split, groups) for name in SIZES]
    macro = {k: np.mean([r[k] for r in results], axis=0) for k in METHODS}
    print(split, "macro MRR", *SIZES)
    for method, scores in macro.items():
        summary(method, scores)
    if split == "val":
        selected = max(VARIANTS, key=lambda k: macro[k].mean())
        print("validation macro selection", selected)
    return macro


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["val", "test"])
    p.add_argument("--groups", action="store_true", help="Also read repeat/first flags from R8 features")
    args = p.parse_args()
    macro_report(args.split, args.groups)
