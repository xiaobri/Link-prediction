"""Reconstruct nine structural features from a strict prefix of the TGB event stream."""
import argparse

import numpy as np


def pair_keys(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Pack the two nonnegative int32 endpoint IDs into an ordered int64 key."""
    return (u.astype(np.int64) << 32) | v


def check_panel(events: np.ndarray, rows: np.ndarray, ids: np.ndarray, x: np.ndarray,
                block_size: int = 1 << 18) -> int:
    """Audit up to 2,048 equally spaced queries, each with its positive and one negative."""
    if (events.ndim != 2 or events.shape[1] != 3 or rows.ndim != 1 or not len(rows)
            or ids.ndim != 2 or ids.shape[0] != len(rows) or ids.shape[1] < 2
            or x.shape != (*ids.shape, 64) or block_size <= 0):
        raise ValueError("Invalid panel shape or block size")

    panel = np.linspace(0, len(rows)-1, min(len(rows), 2048), dtype=np.int64)
    query = rows[panel]
    if query.min() < 0 or query.max() >= len(events):
        raise ValueError("Query row outside the event stream")
    u, positive, t = events[query].T
    neg_col = 1 + np.arange(len(panel)) % (ids.shape[1]-1)
    cols = np.column_stack((np.zeros(len(panel), dtype=np.int64), neg_col))
    v = ids[panel[:, None], cols]
    if not np.array_equal(v[:, 0], positive) or np.any(v[:, 1] == positive) or np.any(v < 0):
        raise ValueError("Sampled positive or negative does not match the panel")

    # Counts require only two arrays indexed by TGB's dense node IDs. Keep pair
    # state for the sampled keys and their reverses, independent of graph size.
    n = max(int(events[:, :2].max()), int(v.max())) + 1
    outgoing = np.zeros(n, np.int64)
    incoming = np.zeros(n, np.int64)
    watched = np.zeros(n, bool)
    watched[u] = watched[v] = True
    targets = np.stack((pair_keys(u[:, None], v), pair_keys(v, u[:, None])), axis=-1)
    keys = np.r_[np.unique(targets), np.iinfo(np.int64).max]
    addresses = np.searchsorted(keys, targets)
    counts = np.zeros(len(keys), np.int64)
    previous = np.full(len(keys), -1, np.int64)

    # Several queries may share a second, even when the panel begins mid-bucket.
    # Searching left in the *entire* stream excludes every event in that second.
    stops = np.searchsorted(events[:, 2], t, side="left")
    expected = np.empty((len(panel), 2, 9), dtype=np.float64)
    cursor = 0
    for q in np.argsort(stops):
        stop = int(stops[q])
        for left in range(cursor, stop, block_size):
            src, dst, time = events[left:min(stop, left+block_size)].T
            np.add.at(outgoing, src, 1)
            np.add.at(incoming, dst, 1)
            possible = watched[src] & watched[dst]
            pairs = pair_keys(src[possible], dst[possible])
            idx = np.searchsorted(keys, pairs)
            hit = keys[idx] == pairs
            np.add.at(counts, idx[hit], 1)
            np.maximum.at(previous, idx[hit], time[possible][hit])
        cursor = stop
        z = expected[q]
        z[:, 0] = outgoing[u[q]]
        z[:, 1] = incoming[u[q]]
        z[:, 2] = outgoing[v[q]]
        z[:, 3] = incoming[v[q]]
        z[:, 4:6] = counts[addresses[q]]
        last = previous[addresses[q]]
        z[:, 6:8] = np.where(last >= 0, t[q] - last, 0)
        z[:, 8] = v[q] == u[q]
    expected[:, :, :8] = np.log1p(expected[:, :, :8])

    actual = x[panel[:, None], cols, :9].astype(np.float32)
    # Allow a float16 rounding step on the log features.
    mismatches = ~np.isclose(actual, expected, rtol=6e-4, atol=1e-6)
    if np.any(mismatches):
        i, j, k = np.argwhere(mismatches)[0]
        raise AssertionError(f"panel row {panel[i]}, event {query[i]}, candidate {cols[i, j]}, "
                             f"feature {k}: got {actual[i, j, k]}, expected {expected[i, j, k]}")
    return len(panel)


def audit(name: str, split: str) -> None:
    from round7.data import folder

    root = folder(name)
    events = np.load(root / "events.npy", mmap_mode="r")
    rows = np.load(root / f"{split}_rows.npy", mmap_mode="r")
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
    x = np.load(root / f"{split}_x.npy", mmap_mode="r")
    checked = check_panel(events, rows, ids, x)
    print(name, split, "queries", checked, "candidates", 2*checked, "features per candidate", 9)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["review", "coin", "flight"])
    p.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    args = p.parse_args()
    for split in args.splits:
        audit(args.name, split)
