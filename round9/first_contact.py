"""Reproduce test-set first-contact comparisons and decompose the equal-graph gain."""
import argparse

import numpy as np

from round5.data import ROOT, boundaries
from round7.data import SIZES, folder
from round7.report import interval

METHODS = ("R8", "pooled", "paths")
SEEDS = range(5)


def pair_keys(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (u.astype(np.int64) << 32) | v


def verify_history(events: np.ndarray, rows: np.ndarray, mult: np.ndarray,
                   flags: np.ndarray) -> None:
    """Rebuild test triples and both prior-contact flags from the complete event stream."""
    _, start = boundaries(events[:, 2])
    if np.any(rows < start):
        raise ValueError("Query outside the test split")
    test = events[start:]
    ordered = test[np.lexsort((test[:, 1], test[:, 0], test[:, 2]))]
    cuts = np.r_[0, 1 + np.flatnonzero(np.any(ordered[1:] != ordered[:-1], axis=1)), len(test)]
    np.testing.assert_array_equal(np.diff(cuts), mult)
    np.testing.assert_array_equal(ordered[cuts[:-1]], events[rows])

    # The first index per pair gives its earliest time because events are sorted.
    # A reverse pair can be absent from the entire stream. Ties never count as past.
    keys, earliest = np.unique(pair_keys(*events[:, :2].T), return_index=True)
    u, v, t = events[rows].T
    for col, pair in enumerate((pair_keys(u, v), pair_keys(v, u))):
        i = np.searchsorted(keys, pair).clip(max=len(keys)-1)
        seen = (keys[i] == pair) & (events[earliest[i], 2] < t)
        np.testing.assert_array_equal(seen, flags[:, col])


def ranks(name: str, n: int) -> np.ndarray:
    rr = np.empty((len(METHODS), len(SEEDS), n), dtype=np.float64)
    for i, method in enumerate(METHODS):
        run, prefix = ("round8", "adaptive") if method == "R8" else ("round9", method)
        for s in SEEDS:
            path = ROOT / "runs" / run / name / f"{prefix}_{s}_test.npy"
            values = np.load(path, mmap_mode="r")
            if values.shape != (n,) or not np.all((values > 0) & (values <= 1)):
                raise ValueError(f"Invalid reciprocal ranks in {path}")
            rr[i, s] = values
    return rr


def contributions(name: str, gains: np.ndarray) -> None:
    """Report signed terms. Cancellation can put the first share outside [0, 1]."""
    for method, (net, first, repeat) in zip(METHODS[:2], gains.mean(axis=-1).T):
        share = first / net if net != 0 else np.nan
        print(name, f"paths-{method}", f"net={net:+.10f}", f"first_term={first:+.10f}",
              f"repeat_term={repeat:+.10f}", f"first_share={share:.6%}")


def report(name: str, verify: bool) -> np.ndarray:
    root = folder(name)
    events = np.load(root / "events.npy", mmap_mode="r")
    rows = np.load(root / "test_rows.npy")
    mult = np.load(root / "test_mult.npy")
    if (rows.ndim != 1 or not len(rows) or rows.shape != mult.shape
            or rows.min() < 0 or rows.max() >= len(events) or mult.min() < 1):
        raise ValueError(f"Invalid rows or counts for {name}")
    x = np.load(root / "test_x.npy", mmap_mode="r")
    flags = x[:, 0, 21:23].copy()
    if flags.shape != (len(rows), 2) or not np.all((flags == 0) | (flags == 1)):
        raise ValueError(f"Invalid history flags for {name}")
    if verify:
        verify_history(events, rows, mult, flags)
        print(name, "verified both history flags and multiplicities", len(rows), "triples")
    seen, reverse = flags.astype(bool).T
    masks = {"all": np.ones(len(rows), bool), "first": ~seen, "repeat": seen}
    if name == "flight":
        masks.update({"neither": ~seen & ~reverse, "reverse-only": ~seen & reverse})

    t = events[rows, 2].astype(np.int64)
    if np.any(t[1:] < t[:-1]):
        raise ValueError("Unsorted queries")
    blocks = (t - t[0]) // 21600 if name == "coin" else (t - t[0] + 43200) // 86400
    rr = ranks(name, len(rows))
    means = rr.mean(axis=1)
    terms = {}
    for label, mask in masks.items():
        weights = mult[mask]
        if not len(weights):
            raise ValueError(f"Empty {name} {label} subset")
        scores = np.average(rr, axis=2, weights=mult * mask)
        print(name, label, "events", weights.sum(), "triples", len(weights),
              "blocks", len(np.unique(blocks[mask])))
        for method, seeds in zip(METHODS, scores):
            print(method, f"MRR={seeds.mean():.10f}", f"sd={seeds.std(ddof=1):.10f}")
        gains = scores[2] - scores[:2]
        terms[label] = gains * (weights.sum() / mult.sum())
        for i, method in enumerate(METHODS[:2]):
            delta = means[2, mask] - means[i, mask]
            lo, hi = interval(delta, blocks[mask], weights)
            print(f"paths-{method}", f"delta={gains[i].mean():+.10f}",
                  f"95%=[{lo:+.10f}, {hi:+.10f}]", f"positive={sum(gains[i] > 0)}/{len(SEEDS)}")
    # Flight's additional groups partition first contacts and must not be counted twice.
    np.testing.assert_allclose(terms["first"] + terms["repeat"], terms["all"], atol=1e-12)
    result = np.stack([terms["all"], terms["first"], terms["repeat"]])
    contributions(name, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-history", action="store_true",
                   help="Check every test triple, event count and direction flag against raw events")
    args = p.parse_args()
    # Equal graph weight within each seed. Take the ratio only after averaging the terms.
    macro = np.mean([report(name, args.verify_history) for name in SIZES], axis=0)
    contributions("macro", macro)
    for method, seeds in zip(METHODS[:2], macro[0]):
        print("macro", f"paths-{method}", f"positive={sum(seeds > 0)}/{len(SEEDS)}")
