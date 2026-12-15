"""Summarize paired runs by event, preserving multiplicities and seed identities."""
import argparse
from pathlib import Path

import numpy as np

from round7.data import SIZES
from round8.run import SEEDS
from round9.prepare import folder as records
from round9.report import subsets
from round10.report import calendar, rank_file
from round10.stability import DRAWS, crossed
from round11.train import ARMS, NEW, OUT, WIDTHS, WIDE, design

PAIRS = ((1, 0), (2, 0), (2, 1))


def read(path: Path, n: int, width: int) -> np.ndarray:
    rr = np.load(path, mmap_mode="r")
    if rr.shape != (n,) or not np.all((rr >= 1/(width+1)) & (rr <= 1)):
        raise ValueError(f"Invalid ranks in {path}")
    return rr


def ranks(protocol: str, name: str, n: int) -> dict[str, np.ndarray]:
    width = WIDTHS[name]
    data = {}
    for method in ARMS[protocol]:
        data[method] = np.stack([read(OUT / name / f"{protocol}_{method}_{s}_test.npy", n, width)
                                 for s in SEEDS])
    if protocol == "transfer":
        data["recency"] = np.broadcast_to(read(WIDE / name / "recency_test.npy", n, width),
                                          (len(SEEDS), n))
        data["joint"] = np.stack([read(rank_file(name, "joint", "rerank", s, "test"), n, width)
                                  for s in SEEDS])
        data["seen_first"] = np.stack([read(OUT / name / f"seen_first_{s}_test.npy", n, width)
                                       for s in SEEDS])
    return data


def estimates(values: np.ndarray, weights: np.ndarray, blocks: np.ndarray,
              graph: int, pairs: tuple[tuple[int, int], ...]) -> tuple[np.ndarray, np.ndarray]:
    """Each source fold is fit independently. Share seed and block draws within a graph."""
    if (values.ndim != 3 or values.shape[1:] != (len(SEEDS), len(weights))
            or blocks.shape != weights.shape or not len(weights) or np.any(weights <= 0)):
        raise ValueError("Invalid paired observations")
    _, ids = np.unique(blocks, return_inverse=True)
    counts = np.bincount(ids, weights=weights)
    mass = np.array([[np.bincount(ids, weights=r*weights) for r in arm] for arm in values])
    means = mass.sum(2) / counts.sum()
    differences = np.stack([mass[i]-mass[j] for i, j in pairs])
    draws = np.random.default_rng(1717+graph).integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    samples = crossed(differences, counts, draws, np.random.default_rng(717+graph))
    return means, samples


def display(names: tuple[str, ...], means: np.ndarray, samples: np.ndarray,
            pairs: tuple[tuple[int, int], ...]) -> None:
    for method, scores in zip(names, means, strict=True):
        print(f"  {method:<11} {scores.mean():.9f} sd={scores.std(ddof=1):.9f}",
              " ".join(f"{s:.15f}" for s in scores))
    for (i, j), sample in zip(pairs, samples, strict=True):
        diff = means[i]-means[j]
        lo, hi = np.quantile(sample, [.025, .975])
        print(f"  {names[i]}-{names[j]} {diff.mean():+.9f} [{lo:+.9f}, {hi:+.9f}]",
              f"wins={(diff>0).sum()}/5")


def report(protocol: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    design(protocol, name)
    blocks, mult = calendar(name, "test")
    data = ranks(protocol, name, len(mult))
    masks = {"all": np.ones(len(mult), bool), **subsets(name, "test")}
    pairs = PAIRS
    if protocol == "transfer":
        pairs += ((2, 4), (2, 3), (5, 2), (3, 5))
        for group, sign in (("repeat", 1), ("first", -1)):
            change = (data["seen_first"] - data["rerank"])[:, masks[group]]
            if np.any(sign * change < 0):
                raise AssertionError("Invalid stable partition")
    elif name in NEW:
        paths = np.load(records(name) / "test_paths.npy", mmap_mode="r")
        support = paths[:, 0, 0, 0] > 0
        masks.update(supported=support, unsupported=~support)

    contributions = {}
    for group, mask in masks.items():
        if not mask.any():
            continue
        print(protocol, name, group, "events", int(mult[mask].sum()),
              "blocks", len(np.unique(blocks[mask])))
        values = np.stack([r[:, mask] for r in data.values()])
        means, samples = estimates(values, mult[mask], blocks[mask], tuple(WIDTHS).index(name), pairs)
        del values
        display(tuple(data), means, samples, pairs)
        contributions[group] = means * (mult[mask].sum() / mult.sum())
        if group == "all":
            overall = means[:3], samples[:len(PAIRS)]
    np.testing.assert_allclose(contributions["all"], contributions.get("first", 0)
                               + contributions.get("repeat", 0), atol=1e-12, rtol=0)
    return overall


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=ARMS)
    parser.add_argument("targets", nargs="*", default=None)
    args = parser.parse_args()
    targets = args.targets or (list(WIDTHS) if args.protocol == "single" else list(SIZES))
    results = {name: report(args.protocol, name) for name in targets}
    if all(name in results for name in SIZES):
        print(args.protocol, "macro over Review, Coin, Flight only")
        macro, samples = (np.mean(array, axis=0) for array in zip(*(results[n] for n in SIZES)))
        display(ARMS[args.protocol], macro, samples, PAIRS)
