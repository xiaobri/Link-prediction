"""Pair R9 predictions with R8 adaptive and select one R9 variant across graphs."""
import argparse

import numpy as np

from round5.data import ROOT
from round7.data import SIZES, folder as panel
from round7.report import interval
from round8.prepare import folder as prior
from round8.report import summary

SEEDS = range(5)
VARIANTS = ("pooled", "paths")
METHODS = ("R8", *VARIANTS)
PAIRS = (("paths", "pooled"), ("paths", "R8"), ("pooled", "R8"))


def subsets(name: str, split: str) -> dict[str, np.ndarray]:
    x = np.load(panel(name) / f"{split}_x.npy", mmap_mode="r")
    seen, reverse = x[:, 0, 21:23].astype(bool).T
    masks = {"repeat": seen, "first": ~seen}
    if name == "flight":
        masks["neither"] = ~(seen | reverse)
    return masks


def paired(label: str, means: dict[str, np.ndarray], blocks: np.ndarray, mult: np.ndarray) -> None:
    for a, b in PAIRS:
        delta = means[a] - means[b]
        print(label, f"{a}-{b}", "gain", np.average(delta, weights=mult),
              "95% time interval", interval(delta, blocks, mult))


def report(name: str, split: str, groups: bool = False) -> dict[str, np.ndarray]:
    old, root = panel(name), ROOT / "runs" / "round9" / name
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
    blocks = (tt - tt[0]) // 21600 if name == "coin" else (tt - tt[0] + 43200) // 86400
    print(name, split, "distinct", len(rows), "events", int(mult.sum()),
          "time blocks", len(np.unique(blocks)))
    masks = subsets(name, split) if groups else {}
    for label, mask in masks.items():
        print(label, "events", int(mult[mask].sum()))

    scores, means = {}, {}
    for method in METHODS:
        path, prefix = (prior(name), "adaptive") if method == "R8" else (root, method)
        rr = np.stack([np.load(path / f"{prefix}_{s}_{split}.npy") for s in SEEDS])
        if rr.shape != (len(SEEDS), len(mult)) or not np.all((rr > 0) & (rr <= 1)):
            raise ValueError(f"Invalid reciprocal ranks for {name} {split} {method}")
        scores[method] = np.average(rr, axis=1, weights=mult)
        means[method] = rr.mean(axis=0, dtype=np.float64)
        summary(method, scores[method])
        print(method, "hits@1/3/10",
              [float(np.average((rr >= 1/h).mean(axis=0), weights=mult)) for h in (1, 3, 10)])
        for label, mask in masks.items():
            if mask.any():
                summary(f"{label} {method}", np.average(rr, axis=1, weights=mult * mask))

    paired("all", means, blocks, mult)
    # Resample only time blocks containing at least one first-contact event.
    if groups and masks["first"].any():
        first = masks["first"]
        paired("first", {k: v[first] for k, v in means.items()}, blocks[first], mult[first])
    return scores


def macro_report(split: str, groups: bool = False) -> dict[str, np.ndarray]:
    results = [report(name, split, groups) for name in SIZES]
    macro = {k: np.mean([r[k] for r in results], axis=0) for k in METHODS}
    print(split, "macro MRR", *SIZES)
    for method, scores in macro.items():
        summary(method, scores)
    if split == "val":
        print("validation macro selection", max(VARIANTS, key=lambda k: macro[k].mean()))
    return macro


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["val", "test"])
    p.add_argument("--groups", action="store_true", help="Include visit history subgroup diagnostics")
    args = p.parse_args()
    macro_report(args.split, args.groups)
