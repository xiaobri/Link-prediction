"""Reconstruct strict PPR snapshots independently and audit final-hop moments."""
import argparse
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from round13.ppr import CONFIGS, Config


def reference(events: np.ndarray, row: int, ids: np.ndarray, cfg: Config) -> np.ndarray:
    """Return [PPR, largest last-hop contribution, sum of squares] per candidate."""
    if cfg.aggregate not in ("last", "sum") or cfg.steps < 1 or not 0 <= cfg.restart < 1:
        raise ValueError("Invalid diffusion settings")
    source, _, time = events[row]
    stop = np.searchsorted(events[:, 2], time, side="left")
    u, v, stamp = events[:stop].T
    keep = u != v
    u, v, stamp = u[keep], v[keep], stamp[keep]
    n = 1 + int(max(source, u.max(initial=0), v.max(initial=0), ids.max()))
    if cfg.aggregate == "last":
        # Canonical undirected pairs, keeping only the most recent event.
        keys = np.minimum(u, v).astype(np.int64) * n + np.maximum(u, v)
        last = len(keys) - 1 - np.unique(keys[::-1], return_index=True)[1]
        u, v, stamp = u[last], v[last], stamp[last]

    # Use actual query ages. Taobao spans thousands of one-day half-lives.
    dtype = np.longdouble if cfg.half_life_days == 1 else np.float64
    weight = np.ones(len(stamp), dtype=dtype)
    if cfg.half_life_days is not None:
        weight = np.exp2((stamp.astype(dtype) - time) / (86400 * cfg.half_life_days))
        if np.any(weight == 0):
            raise ArithmeticError("Insufficient exponent range for age-based weights")
    adjacency = csr_matrix((weight, (u, v)), shape=(n, n))
    adjacency = adjacency + adjacency.T
    adjacency.sum_duplicates()
    degree = adjacency.sum(axis=1).A1
    degree[degree == 0] = 1
    p = np.zeros(n, dtype=dtype)
    p[source] = 1
    for _ in range(cfg.steps - 1):
        p = (1 - cfg.restart) * (adjacency @ (p / degree))
        p[source] += cfg.restart

    # The full vector recurrence checks the score independently of the moments.
    scaled = (1 - cfg.restart) * p / degree
    score = adjacency @ scaled
    score[source] += cfg.restart
    result = np.empty((len(ids), 3), dtype=np.float64)
    result[:, 0] = score[ids]
    for i, dest in enumerate(ids):
        start, end = adjacency.indptr[dest:dest+2]
        incoming = adjacency.data[start:end] * scaled[adjacency.indices[start:end]]
        result[i, 1] = incoming.max(initial=0)
        result[i, 2] = incoming @ incoming
    return result


def check_moments(flow: np.ndarray, restart: np.ndarray) -> None:
    """Necessary bounds for nonnegative contributions with a fixed restart term."""
    if not np.isfinite(flow).all() or np.any(flow < 0):
        raise ValueError("Invalid contribution")
    score, largest, squares = np.moveaxis(flow, -1, 0)
    mass = score - restart
    # Subtracting the restart can lose a few digits on self candidates.
    slack = 1e-10 * score + 1e-24
    if (np.any(score > 1 + 1e-10) or np.any(largest > mass + slack)
            or np.any((largest == 0) & (mass > slack))
            or np.any(squares + slack * largest < largest ** 2)
            or np.any(squares > (mass + slack) * largest)):
        raise ValueError("Inconsistent final-hop moments")


def audit(root: Path, name: str, split: str) -> None:
    if split not in ("val", "test"):
        raise ValueError("Expected val or test")
    base = root / "runs/round7" / name
    dest = root / "runs/round15" / name
    panel = dest if split == "val" else base
    events = np.load(base / "events.npy", mmap_mode="r")
    rows = np.load(panel / f"{split}_rows.npy", mmap_mode="r")
    ids = np.load(panel / f"{split}_ids.npy", mmap_mode="r")
    flow = np.load(dest / f"{split}_flow.npy", mmap_mode="r")
    if (events.ndim != 2 or events.shape[1] != 3 or rows.ndim != 1 or not len(rows)
            or ids.shape != (len(rows), 101) or flow.shape != (*ids.shape, 3)
            or flow.dtype != np.float64 or rows[0] < 0 or rows[-1] >= len(events)
            or np.any(rows[1:] <= rows[:-1]) or np.any(events[1:, 2] < events[:-1, 2])):
        raise ValueError("Invalid flow panel or chronology")
    if split == "test":
        np.testing.assert_array_equal(rows, np.arange(len(events) - len(rows), len(events)))
    cfg = CONFIGS[name]
    previous = root / "runs/round13/ppr" / name / "test_scores.npy"
    old = np.load(previous, mmap_mode="r") if split == "test" and previous.exists() else None
    old_rr = np.load(previous.with_name("test_rr.npy"), mmap_mode="r") if old is not None else None
    if old is not None and (old.shape != ids.shape or old_rr.shape != rows.shape):
        raise ValueError("Mismatched round 13 score panel")
    for start in range(0, len(rows), 8192):
        sl = slice(start, start + 8192)
        query = events[rows[sl]]
        np.testing.assert_array_equal(ids[sl, 0], query[:, 1])
        check_moments(flow[sl], cfg.restart * (ids[sl] == query[:, :1]))
        if old is not None:
            scores = flow[sl, :, 0]
            np.testing.assert_allclose(scores, old[sl], rtol=1e-13, atol=0.)
            # Midrank averages first and last occupied rank, retaining duplicates.
            first = 1 + (scores > scores[:, :1]).sum(axis=1)
            last = (scores >= scores[:, :1]).sum(axis=1)
            np.testing.assert_array_equal(2. / (first + last), old_rr[sl])

    for pos in sorted({0, len(rows) // 2, len(rows) - 1}):
        expected = reference(events, int(rows[pos]), ids[pos], cfg)
        np.testing.assert_allclose(flow[pos], expected, rtol=1e-10, atol=1e-24,
                                   err_msg=f"{name} {split} query {pos}")
        errors = np.abs(flow[pos] - expected).max(axis=0)
        print(name, split, pos, "max errors (score, max, sq)", errors.tolist(), flush=True)
    print(name, split, len(rows), "lists checked, compared prior scores and RR", old is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=CONFIGS)
    parser.add_argument("--split", choices=("val", "test"))
    args = parser.parse_args()
    for graph in args.graphs:
        for group in (args.split,) if args.split else ("val", "test"):
            audit(Path(os.environ["LP_ROOT"]), graph, group)
