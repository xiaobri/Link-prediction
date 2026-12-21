"""Independent sparse matrix checks of completed PPR runs at three fixed queries."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from round13.ppr import CONFIGS, Config, google_batches, reciprocal, sample_positions


def reference(events: np.ndarray, row: int, ids: np.ndarray, cfg: Config) -> np.ndarray:
    """Build a fresh graph at exactly one cutoff, using age-based weights."""
    source, _, time = events[row]
    cutoff = np.searchsorted(events[:, 2], time, side="left")
    u, v, stamp = events[:cutoff].T
    keep = u != v
    u, v, stamp = u[keep], v[keep], stamp[keep]
    n = 1 + int(max(events[:, :2].max(), ids.max()))
    if cfg.aggregate == "last":
        pairs = np.minimum(u, v).astype(np.int64) * n + np.maximum(u, v)
        # First reversed occurrence = latest, independent of direction.
        take = np.unique(pairs[::-1], return_index=True)[1]
        u, v, stamp = u[::-1][take], v[::-1][take], stamp[::-1][take]
    precision = np.longdouble if cfg.half_life_days == 1 else np.float64
    w = np.ones(len(stamp), precision)
    if cfg.half_life_days is not None:
        w = np.exp2((stamp.astype(precision) - time) / (cfg.half_life_days * 86400.))
    a = csr_matrix((w, (u, v)), shape=(n, n))
    a = a + a.T
    degree = a.sum(axis=1).A1
    degree[degree == 0.] = 1.
    x = np.zeros(n, dtype=np.float64)
    x[source] = 1.
    for _ in range(cfg.steps):
        x = (1. - cfg.restart) * (a @ (x / degree))
        x[source] += cfg.restart
    return x[ids]


def audit(root: Path, name: str, sample: bool = False, batch_check: bool = False) -> None:
    panel = root / "runs/round7" / name
    dest = root / "runs/round13/ppr" / name
    prefix = "batch256_test" if batch_check else "sample_test" if sample else "test"
    meta = json.loads((dest / f"{prefix}.json").read_text())
    events, rows, ids = [np.load(panel / f"{k}.npy", mmap_mode="r")
                         for k in ("events", "test_rows", "test_ids")]
    if batch_check:
        events = google_batches(events, int(rows[0]))
    if sample:
        positions = np.load(dest / "sample_test_positions.npy")
        np.testing.assert_array_equal(positions, sample_positions(len(rows)))
        if hashlib.sha256(memoryview(positions)).hexdigest() != meta["hashes"]["positions"]:
            raise ValueError(f"{name} sample index digest mismatch")
        rows, ids = rows[positions], ids[positions]
    scores, rr = [np.load(dest / f"{prefix}_{k}.npy", mmap_mode="r") for k in ("scores", "rr")]
    if scores.shape != ids.shape or rr.shape != rows.shape or float(rr.mean()) != meta["mrr"]:
        raise ValueError("Mismatched PPR summary")
    for key, a in (("events", events), ("rows", rows), ("ids", ids), ("scores", scores), ("rr", rr)):
        if hashlib.sha256(memoryview(a)).hexdigest() != meta["hashes"][key]:
            raise ValueError(f"{name} {key} digest mismatch")
    for start in range(0, len(rows), 8192):
        sl = slice(start, start + 8192)
        np.testing.assert_array_equal(reciprocal(scores[sl]), rr[sl])
    for k in (0, len(rows) // 2, len(rows) - 1):
        expected = reference(events, int(rows[k]), ids[k], CONFIGS[name])
        np.testing.assert_allclose(scores[k], expected, rtol=1e-10, atol=1e-24)
        print(name, k, "max score error", float(np.max(np.abs(scores[k] - expected))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=CONFIGS)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--batch-check", action="store_true")
    args = parser.parse_args()
    for graph in args.names:
        audit(Path(os.environ["LP_ROOT"]), graph, args.sample, args.batch_check)
