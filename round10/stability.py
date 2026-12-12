"""Sensitivity of MRR differences to paired seed and time-block resampling."""
import argparse

import numpy as np

from round7.data import SIZES
from round9.report import subsets
from round10.report import METHODS, PAIRS, SEEDS, calendar, rank_file

DRAWS = 10000


def block_totals(name: str, protocol: str, split: str,
                 group: str = "all") -> tuple[np.ndarray, np.ndarray]:
    """Compress full panels to event-weighted paired differences per seed and block."""
    blocks, mult = calendar(name, split)
    mask = slice(None) if group == "all" else subsets(name, split)[group]
    _, ids = np.unique(blocks[mask], return_inverse=True)
    counts = np.bincount(ids, weights=mult[mask])
    if not len(counts):
        raise ValueError("No observations in this group")
    seeds = SEEDS[protocol]
    totals = np.empty((len(METHODS), len(seeds), len(counts)))
    for i, method in enumerate(METHODS):
        for seed in seeds:
            path = rank_file(name, protocol, method, seed, split)
            rr = np.load(path, mmap_mode="r")
            if rr.shape != mult.shape or not np.all((rr >= 1 / (SIZES[name] + 1)) & (rr <= 1)):
                raise ValueError(f"Invalid reciprocal ranks in {path}")
            totals[i, seed] = np.bincount(ids, weights=rr[mask] * mult[mask])
    return np.stack([totals[i] - totals[j] for i, j in PAIRS]), counts


def seed_draws(protocol: str, graph: int) -> np.ndarray:
    """Joint models share each fit across all graphs. Transfer folds fit separately."""
    n = len(SEEDS[protocol])
    rng = np.random.default_rng(1717 if protocol == "joint" else 1717 + graph)
    return rng.integers(n, size=(DRAWS, n))


def crossed(mass: np.ndarray, counts: np.ndarray, seeds: np.ndarray,
            rng: np.random.Generator) -> np.ndarray:
    """Cross each resampled seed list with one resampled block list for all pairs."""
    draws = np.empty((len(mass), len(seeds)))
    for start in range(0, len(seeds), 100):
        sl = slice(start, start + 100)
        selected = seeds[sl]
        blocks = rng.integers(len(counts), size=(len(selected), len(counts)))
        # All sampled seeds see the same blocks. Weight repeated events again each
        # time their block is drawn, including in the denominator.
        sampled = mass[:, selected[:, :, None], blocks[:, None, :]]
        draws[:, sl] = sampled.sum(axis=(2, 3)) / (selected.shape[1] * counts[blocks].sum(1))
    return draws


def summarize(name: str, estimates: np.ndarray, draws: np.ndarray) -> None:
    for (i, j), value, samples in zip(PAIRS, estimates, draws, strict=True):
        lo, hi = np.quantile(samples, [.025, .975])
        print(name, f"{METHODS[i]}-{METHODS[j]}", f"delta={value:+.9f}",
              f"seed-and-block 95%=[{lo:+.9f}, {hi:+.9f}]")


def report(protocol: str, split: str, group: str = "all") -> None:
    if (protocol not in SEEDS or split not in ("val", "test")
            or (protocol == "transfer" and split != "test")):
        raise ValueError("Use joint val, joint test or transfer test")
    print(protocol, split, group, "draws", DRAWS, "paired seeds", len(SEEDS[protocol]))
    print("Few seeds. Treat intervals as a sensitivity analysis conditional on these graphs.")
    points, samples = [], []
    for graph, name in enumerate(SIZES):
        if group == "neither" and name != "flight":
            continue
        mass, counts = block_totals(name, protocol, split, group)
        estimate = mass.sum(axis=2).mean(axis=1) / counts.sum()
        # Retain the time-block stream from round10.report for direct comparison.
        draws = crossed(mass, counts, seed_draws(protocol, graph),
                        np.random.default_rng(717 + graph))
        summarize(name, estimate, draws)
        points.append(estimate)
        samples.append(draws)
    if len(points) > 1:
        summarize("macro", np.mean(points, axis=0), np.mean(samples, axis=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", choices=SEEDS)
    p.add_argument("split", nargs="?", default="test", choices=("val", "test"))
    p.add_argument("--group", default="all", choices=("all", "first", "repeat", "neither"))
    args = p.parse_args()
    report(args.protocol, args.split, args.group)
