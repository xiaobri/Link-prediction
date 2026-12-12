"""Directly recompute sampled temporal features from earlier TGB events on CPU."""
import argparse

import numpy as np

TAUS = np.array([300, 7200, 86400, 259200, 604800, 1209600, 2592000, 31536000])
LAGS = np.array([1, 2, 3, 6, 7, 14, 21, 28])


def pair_keys(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (u.astype(np.int64) << 32) | v


def histories(events: np.ndarray, u: np.ndarray, v: np.ndarray,
              block_size: int) -> dict[int, np.ndarray]:
    """Scan once, retaining timestamps only for sampled pairs and their reverses."""
    watched = np.zeros(max(int(u.max()), int(v.max())) + 2, dtype=bool)
    watched[u] = watched[v] = True
    keys = np.unique([pair_keys(u[:, None], v), pair_keys(v, u[:, None])])
    chunks = {int(key): [] for key in keys}
    for start in range(0, len(events), block_size):
        src, dst, t = events[start:start+block_size].T
        # IDs above the sampled maximum map to the unused last slot.
        possible = watched.take(src, mode="clip") & watched.take(dst, mode="clip")
        pairs = pair_keys(src[possible], dst[possible])
        hit = np.isin(pairs, keys, kind="sort")
        matches, times = pairs[hit], t[possible][hit]
        for key in np.unique(matches):
            chunks[int(key)].append(times[matches == key])
    return {key: np.concatenate(parts) if parts else np.empty(0, dtype=np.int32)
            for key, parts in chunks.items()}


def reference(times: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum each historical event directly, including repeated edges on the same day."""
    prior = times[:np.searchsorted(times, t, side="left")].astype(np.int64)
    decay = np.exp((prior[:, None] - t) / TAUS).sum(axis=0)
    days = (prior + 43200) // 86400
    wanted = (t + 43200) // 86400 - LAGS
    counts = np.searchsorted(days, wanted, side="right") - np.searchsorted(days, wanted)
    return np.log1p(decay), np.log1p(counts)


def check_panel(events: np.ndarray, rows: np.ndarray, ids: np.ndarray, base: np.ndarray,
                x: np.ndarray, block_size: int = 1 << 18) -> tuple[int, float, float]:
    """Check source invariance and copied columns, then one positive and negative per row."""
    if (events.ndim != 2 or events.shape[1] != 3 or rows.ndim != 1 or not len(rows)
            or ids.ndim != 2 or ids.shape[0] != len(rows) or ids.shape[1] < 2
            or base.shape != (*ids.shape, 64) or x.shape != (*ids.shape, 128)
            or block_size <= 0):
        raise ValueError("Invalid panel shape or block size")
    panel = np.linspace(0, len(rows)-1, min(128, len(rows)), dtype=np.int64)
    query = rows[panel]
    if query.min() < 0 or query.max() >= len(events):
        raise ValueError("Query row outside the event stream")
    u, positive, t = events[query].T
    neg_col = 1 + np.arange(len(panel)) % (ids.shape[1]-1)
    cols = np.column_stack((np.zeros(len(panel), dtype=np.int64), neg_col))
    v = ids[panel[:, None], cols]
    if not np.array_equal(v[:, 0], positive) or np.any(v[:, 1] == positive) or np.any(v < 0):
        raise ValueError("Sampled positive or negative does not match the panel")
    sampled = x[panel]
    np.testing.assert_array_equal(sampled[:, :, :32], base[panel, :, :32])
    if not np.all(sampled[:, :, 112:] == sampled[:, :1, 112:]):
        raise AssertionError("Source features differ across candidates")

    stop = np.searchsorted(events[:, 2], t.max(), side="left")
    history = histories(events[:stop], u, v, block_size)
    direct = pair_keys(u[:, None], v)
    reverse = pair_keys(v, u[:, None])
    expected = np.empty((len(panel), 2, 32), dtype=np.float64)
    for i, j in np.ndindex(direct.shape):
        f, fd = reference(history[direct[i, j]], int(t[i]))
        r, rd = reference(history[reverse[i, j]], int(t[i]))
        expected[i, j] = np.concatenate([f, r, fd, rd])

    actual = sampled[np.arange(len(panel))[:, None], cols, 80:112].astype(np.float64)
    # Account for half-precision rounding including one subnormal step near zero.
    mismatch = ~np.isclose(actual, expected, rtol=1e-3, atol=2**-24)
    if mismatch.any():
        i, j, k = np.argwhere(mismatch)[0]
        raise AssertionError(f"panel row {panel[i]}, event {query[i]}, candidate {cols[i, j]}, "
                             f"feature {80+k}: got {actual[i, j, k]}, expected {expected[i, j, k]}")
    error = np.abs(actual - expected)
    normal = expected >= np.finfo(np.float16).tiny
    relative = (error[normal] / expected[normal]).max(initial=0.0)
    return len(panel), float(error.max()), float(relative)


def audit(name: str, split: str) -> None:
    from round5.data import ROOT
    from round7.data import folder

    root = folder(name)
    events = np.load(root / "events.npy", mmap_mode="r")
    rows = np.load(root / f"{split}_rows.npy", mmap_mode="r")
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
    base = np.load(root / f"{split}_x.npy", mmap_mode="r")
    x = np.load(ROOT / "runs/round8" / name / f"{split}_x.npy", mmap_mode="r")
    n, absolute, relative = check_panel(events, rows, ids, base, x)
    print(name, split, "queries", n, "pair candidates", 2*n, "features per candidate", 32,
          f"max_abs={absolute:.6g}", f"max_rel_fp16_normal={relative:.6g}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["review", "coin", "flight"])
    p.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    args = p.parse_args()
    for split in args.splits:
        audit(args.name, split)
