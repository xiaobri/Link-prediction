"""Compare path methods under joint training or held-out graph transfer."""
import argparse
from pathlib import Path

import numpy as np

from round5.data import ROOT
from round7.data import SIZES, folder as panel

METHODS = ("paths", "fixed", "rerank")
PAIRS = ((1, 0), (2, 0), (2, 1))
SEEDS = {"joint": range(5), "transfer": range(3)}


def rank_file(name: str, protocol: str, method: str, seed: int, split: str) -> Path:
    # Only the joint four-record baseline can reuse a previous checkpoint.
    if protocol == "joint" and method == "paths":
        return ROOT / "runs/round9" / name / f"paths_{seed}_{split}.npy"
    return ROOT / "runs/round10" / name / f"{protocol}_{method}_{seed}_{split}.npy"


def support(paths: np.ndarray, n: int, candidates: int) -> tuple[np.ndarray, np.ndarray]:
    """Count records on the positive and on the best-supported candidate."""
    if paths.shape != (n, candidates, 8, 16) or paths.dtype != np.uint8:
        raise ValueError("Expected eight 16-byte records per candidate")
    positive = np.empty(n, np.uint8)
    maximum = np.empty(n, np.uint8)
    for start in range(0, n, 8192):
        sl = slice(start, start + 8192)
        flags = paths[sl, :, :, 0].copy()
        if np.any((flags != 0) & (flags != 255)) or np.any(flags[..., 1:] > flags[..., :-1]):
            raise ValueError("Invalid path flags or noncontiguous padding")
        count = np.count_nonzero(flags, axis=-1)
        positive[sl] = count[:, 0]
        maximum[sl] = count.max(axis=1)
    return positive, maximum


def groups(name: str, split: str, n: int) -> dict[str, np.ndarray]:
    candidates = SIZES[name] + 1
    x = np.load(panel(name) / f"{split}_x.npy", mmap_mode="r")
    if x.shape != (n, candidates, 64):
        raise ValueError("Invalid history panel")
    flags = x[:, 0, 21:23].copy()
    if np.any((flags != 0) & (flags != 1)):
        raise ValueError("Invalid history flags")
    seen, reverse = flags.astype(bool).T
    masks = {"all": np.ones(n, bool), "first": ~seen, "repeat": seen}
    if name == "flight":
        masks["neither"] = ~(seen | reverse)
    paths = np.load(ROOT / "runs/round10" / name / f"{split}_paths.npy", mmap_mode="r")
    positive, maximum = support(paths, n, candidates)
    # Extra slots matter above four. Competition is possible from two onward.
    masks.update({"positive>4": positive > 4, "positive<=4": positive <= 4,
                  "any>4": maximum > 4, "all<=4": maximum <= 4,
                  "max2-4": (maximum >= 2) & (maximum <= 4), "max0-1": maximum <= 1})
    return masks


def calendar(name: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    root = panel(name)
    events = np.load(root / "events.npy", mmap_mode="r")
    rows = np.load(root / f"{split}_rows.npy")
    mult = np.load(root / f"{split}_mult.npy")
    if (rows.ndim != 1 or not len(rows) or mult.shape != rows.shape
            or rows.dtype.kind not in "iu" or mult.dtype.kind not in "iu"
            or rows.min() < 0 or rows.max() >= len(events) or mult.min() < 1):
        raise ValueError(f"Invalid rows or multiplicities for {name} {split}")
    t = events[rows, 2].astype(np.int64)
    if np.any(t[1:] < t[:-1]):
        raise ValueError("Unsorted query times")
    blocks = (t - t[0]) // 21600 if name == "coin" else (t - t[0] + 43200) // 86400
    return blocks, mult.astype(np.float64)


def bootstrap(means: np.ndarray, blocks: np.ndarray, weights: np.ndarray,
              rng: np.random.Generator) -> np.ndarray:
    """R7 paired block estimates, retaining matched draws for equal-graph averaging."""
    _, ids = np.unique(blocks, return_inverse=True)
    counts = np.bincount(ids, weights=weights)
    mass = np.stack([np.bincount(ids, weights=weights * (means[i] - means[j]))
                     for i, j in PAIRS])
    draws = np.empty((len(PAIRS), 10000))
    for start in range(0, draws.shape[1], 100):
        idx = rng.integers(len(counts), size=(100, len(counts)))
        draws[:, start:start+100] = mass[:, idx].sum(axis=2) / counts[idx].sum(axis=1)
    return draws


def summarize(scores: np.ndarray, hits: np.ndarray | None, draws: np.ndarray) -> None:
    for i, method in enumerate(METHODS):
        seeds = scores[i]
        print(method, f"MRR={seeds.mean():.9f}", f"sd={seeds.std(ddof=1):.9f}",
              "seeds", " ".join(f"{s:.9f}" for s in seeds))
        if hits is not None:
            print(method, "Hits@1/3/10", " ".join(f"{h:.8f}" for h in hits[i].mean(axis=0)))
    for (i, j), samples in zip(PAIRS, draws, strict=True):
        delta = scores[i] - scores[j]
        lo, hi = np.quantile(samples, [.025, .975])
        print(f"{METHODS[i]}-{METHODS[j]}", f"delta={delta.mean():+.9f}",
              f"95%=[{lo:+.9f}, {hi:+.9f}]", f"wins={sum(delta > 0)}/{len(delta)}")


def report(name: str, protocol: str, split: str,
           overall_only: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (protocol not in SEEDS or split not in ("val", "test")
            or (protocol == "transfer" and split != "test")):
        raise ValueError("Use joint val, joint test or transfer test")
    seeds = SEEDS[protocol]
    blocks, mult = calendar(name, split)
    masks = {"all": np.ones(len(mult), bool)} if overall_only else groups(name, split, len(mult))
    scores = {key: np.empty((len(METHODS), len(seeds))) for key in masks}
    hits = np.empty((len(METHODS), len(seeds), 3))
    means = np.zeros((len(METHODS), len(mult)))
    for i, method in enumerate(METHODS):
        for seed in seeds:
            path = rank_file(name, protocol, method, seed, split)
            rr = np.load(path, mmap_mode="r")
            if rr.shape != mult.shape or not np.all((rr >= 1 / (SIZES[name] + 1)) & (rr <= 1)):
                raise ValueError(f"Invalid reciprocal ranks in {path}")
            means[i] += rr
            hits[i, seed] = [np.average(rr >= 1/k, weights=mult) for k in (1, 3, 10)]
            for key, mask in masks.items():
                if mask.any():
                    scores[key][i, seed] = np.average(rr, weights=mult * mask)
    means /= len(seeds)
    # Use independent resamples on different graphs. Methods always share the draw.
    rng = np.random.default_rng(717 + tuple(SIZES).index(name))
    for key, mask in masks.items():
        weights = mult[mask]
        print(protocol, split, name, key, f"triples={len(weights)} ({mask.mean():.6%})",
              f"events={int(weights.sum())} ({weights.sum()/mult.sum():.6%})",
              f"blocks={len(np.unique(blocks[mask]))}")
        if not len(weights):
            continue
        draws = bootstrap(means[:, mask], blocks[mask], weights, rng)
        summarize(scores[key], hits if key == "all" else None, draws)
        if key == "all":
            full_draws = draws
    return scores["all"], hits, full_draws


def macro_report(protocol: str, split: str, overall_only: bool = False) -> None:
    results = [report(name, protocol, split, overall_only) for name in SIZES]
    print(protocol, split, "macro", *SIZES)
    # Compute seed SD after averaging across graphs, never across pooled events.
    summarize(*(np.mean(values, axis=0) for values in zip(*results, strict=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", choices=SEEDS)
    p.add_argument("split", choices=("val", "test"))
    p.add_argument("--overall-only", action="store_true", help="Skip loading history and path masks")
    args = p.parse_args()
    macro_report(args.protocol, args.split, args.overall_only)
