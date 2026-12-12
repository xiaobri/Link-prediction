"""Independent CPU audit of the sampled training rows and complete TGB panels."""
import argparse
from collections import Counter

import numpy as np

from round6.data import DIGESTS, folder

# First the log1p counts/ages, then the indicators. All use strictly earlier rows.
LOG_COLS = (0, 1, 10, 11, 20, 21, 31, 35, 49, 86, 87)
COLS = LOG_COLS + (19, 26, 27, 48)


def check_candidates(e: np.ndarray, rows: np.ndarray, ids: np.ndarray,
                     weights: np.ndarray | None) -> np.ndarray:
    """Check the full lists and return an unmasked negative column for each query."""
    base = int(e[:, 0].max()) + 1
    size = int(e[:, 1].max()) + 1 - base
    np.testing.assert_array_equal(ids[:, 0], e[rows, 1])
    if weights is not None:
        if weights.shape != ids.shape or np.any(weights[:, 0] != 0):
            raise ValueError("Bad training weights or nonzero positive log weight")

    # Identify other positives from the full stream, including unsampled training events.
    times = e[:, 2].copy()
    start = np.searchsorted(times, times[rows])
    stop = np.searchsorted(times, times[rows], side="right")
    available = np.full(len(rows), size)
    for q in np.flatnonzero(stop - start > 1):
        u, d, _ = e[rows[q]]
        block = e[start[q]:stop[q]]
        others = set(block[block[:, 0] == u, 1]) - {d}
        available[q] -= len(others)
        if others:
            mask = np.isin(ids[q], list(others))
            if weights is None and mask.any():
                raise ValueError("Simultaneous positive among evaluation negatives")
            if weights is not None and not np.isneginf(weights[q, mask]).all():
                raise ValueError("Unmasked simultaneous training positive")

    negative = np.empty(len(rows), dtype=np.int64)
    for i in range(0, len(rows), 2048):
        sl = slice(i, i + 2048)
        part = ids[sl]
        if np.any((part != -1) & ((part < base) | (part >= base + size))):
            raise ValueError("Invalid candidate ID")
        if np.any((part[:, :-1] == -1) & (part[:, 1:] != -1)):
            raise ValueError("Non-trailing padding")
        ordered = np.sort(part, axis=1)
        if np.any((ordered[:, 1:] >= 0) & (ordered[:, :-1] == ordered[:, 1:])):
            raise ValueError("Duplicate candidate")
        valid = part >= 0
        if weights is None:
            np.testing.assert_array_equal(valid.sum(1), available[sl])
        else:
            w = weights[sl]
            mask = np.isneginf(w)
            if np.any((~mask & ~valid) | (~mask & ((w < 0) | ~np.isfinite(w)))):
                raise ValueError("Bad training log weight")
            for q, k in zip(*np.nonzero(mask & valid)):
                r = i + q
                same = e[start[r]:stop[r]]
                if part[q, k] not in same[same[:, 0] == e[rows[r], 0], 1]:
                    raise ValueError("Masked a valid training negative")
            valid &= ~mask
            np.testing.assert_allclose(np.exp(w).sum(1), available[sl], rtol=1e-5)
        if np.any(valid.sum(1) < 2):
            raise ValueError("No usable negative")
        # Vary the checked column without selecting right padding or a masked entry.
        k = 1 + rows[sl] % (part.shape[1] - 1)
        negative[sl] = np.where(valid[np.arange(len(part)), k], k, 1 + valid[:, 1:].argmax(1))
    return negative


def check_features(e: np.ndarray, rows: np.ndarray, ids: np.ndarray,
                   negative: np.ndarray, x: np.ndarray) -> None:
    """Replay once in Python, stopping before the first event in each query second."""
    counts, changes, visits, exits = Counter(), Counter(), Counter(), Counter()
    last_item, last_user, last_time = {}, {}, {}
    prior = {}
    cursor = 0
    for begin in range(0, len(rows), 2048):
        sl = slice(begin, begin + 2048)
        truth = np.empty((len(rows[sl]), 2, len(COLS)), np.float32)
        for i, r in enumerate(rows[sl]):
            u, _, t = e[r]
            while cursor < r and e[cursor, 2] < t:
                a, d, stamp = e[cursor]
                if a in last_item and last_item[a] != d:
                    changes[a] += 1
                    exits[a, last_item[a]] += 1
                counts[a] += 1
                counts[d] += 1
                visits[a, d] += 1
                last_item[a], last_user[d] = d, a
                last_time[a] = last_time[d] = stamp
                prior[a, d] = (stamp, counts[a], counts[d])
                cursor += 1
            q = begin + i
            for j, d in enumerate((ids[q, 0], ids[q, negative[q]])):
                seen = (u, d) in prior
                same = last_item.get(u) == d
                stamp, pos, page_pos = prior.get((u, d), (t, counts[u], counts[d]))
                updates = counts[d] - page_pos
                # Each completed visit has one exit. A current visit has not exited yet.
                returns = exits[u, d] - int(seen and not same)
                truth[i, j] = (counts[u], t - last_time.get(u, t), counts[d],
                               t - last_time.get(d, t), visits[u, d], t - stamp,
                               counts[u] - pos, returns, updates, changes[u], exits[u, d],
                               last_user.get(d) == u, seen, same, updates > 0)
        np.log1p(truth[:, :, :len(LOG_COLS)], out=truth[:, :, :len(LOG_COLS)])
        cols = np.column_stack((np.zeros(len(truth), np.int64), negative[sl]))
        actual = x[sl][np.arange(len(truth))[:, None], cols][:, :, COLS]
        np.testing.assert_allclose(actual.astype(np.float32), truth, rtol=6e-4, atol=1e-6,
                                   equal_nan=False, err_msg=f"Panel block starts at {begin}")


def audit(name: str, split: str) -> None:
    root = folder(name)
    e = np.load(root / "events.npy")
    rows = np.load(root / f"{split}_rows.npy")
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
    x = np.load(root / f"{split}_base.npy", mmap_mode="r")
    if not len(rows) or len(rows) != len(ids) or x.shape != (*ids.shape, 88):
        raise ValueError("Bad panel shape")
    t = e[:, 2]
    if (np.diff(t) < 0).any() or (np.diff(rows) <= 0).any():
        raise ValueError("Unsorted events or repeated query indices")
    a, b = np.searchsorted(t, np.quantile(t, [0.7, 0.85]), side="right")
    weights = None
    if split == "train":
        if rows[0] < 0 or rows[-1] >= a:
            raise ValueError("Training row outside training interval")
        weights = np.load(root / "train_log_w.npy", mmap_mode="r")
    else:
        expected = np.arange(a, b) if split == "val" else np.arange(b, len(e))
        np.testing.assert_array_equal(rows, expected)
    negative = check_candidates(e, rows, ids, weights)
    check_features(e, rows, ids, negative, x)
    print(name, split, "rows", len(rows), "candidate vectors", 2 * len(rows),
          "features per vector", len(COLS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=DIGESTS)
    parser.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    args = parser.parse_args()
    for panel in args.splits:
        audit(args.name, panel)
