"""Cross-check IDs and selected causal features independently of the C++ implementation."""
import argparse
from collections import Counter, defaultdict

import numpy as np

from round5.data import OUT, boundaries
from round5.prepare import buckets


def audit(split: str) -> None:
    events = np.load(OUT / "events.npy")
    base = int(events[:, 0].max()) + 1
    m = int(events[:, 1].max()) + 1 - base
    a, b = boundaries(events[:, 2])
    lo, hi = {"train": (0, a), "val": (a, b), "test": (b, len(events))}[split]
    if split == "train":
        ids = np.load(OUT / "train_local.npy") + base
        weights = np.load(OUT / "train_log_w.npy")
        np.testing.assert_allclose(np.exp(weights).sum(1), m, rtol=1e-5)
    else:
        ids = np.load(OUT / f"{split}_ids.npy")
    x = np.load(OUT / f"{split}.npy", mmap_mode="r")
    if x.shape[:2] != ids.shape:
        raise AssertionError("Candidate alignment")
    np.testing.assert_array_equal(events[lo:hi, 1], ids[:, 0])
    order = np.sort(ids, axis=1)
    if np.any((order[:, 1:] == order[:, :-1]) & (order[:, 1:] >= 0)):
        raise AssertionError("Duplicate candidate")
    if np.any((ids != -1) & ((ids < base) | (ids >= base+m))):
        raise AssertionError("Candidate out of range")
    cols = [0, 10, 20, 26, 27, 48, 49, 88, 94, 103]
    # Check the positive and a deterministic sample of other columns on every row.
    src_count, pair_count, replies, pair_replies = Counter(), Counter(), Counter(), Counter()
    page_times = defaultdict(list)
    editor, last, prior = {}, {}, {}
    rows, indices, expected = [], [], []
    for i, j in buckets(events[:hi, 2]):
        if i >= lo:
            for r in range(i, j):
                u, v, t = events[r]
                q = r-lo
                same_time = {d for s, d, _ in events[i:j] if s == u and d != v}
                if split != "train":
                    if (ids[q] >= 0).sum() != m - len(same_time) or any(d in ids[q] for d in same_time):
                        raise AssertionError("Wrong filtered catalog")
                for k in (0, 1, 1 + q % (ids.shape[1]-1)):
                    d = ids[q, k]
                    if d < 0:
                        continue
                    times = page_times[d]
                    seen = (u, d) in prior
                    edits = len(times) - prior.get((u, d), len(times))
                    delay = t - times[-edits] if edits else 0
                    expected.append([src_count[u], len(times), pair_count[u, d], seen,
                                     last.get(u) == d, edits > 0, edits, replies[u],
                                     pair_replies[u, d], delay])
                    rows.append(q)
                    indices.append(k)
        for u, d, t in events[i:j]:
            if ((u, d) in prior and editor[d] != u and page_times[d][-1] < t):
                replies[u] += 1
                pair_replies[u, d] += 1
            src_count[u] += 1
            pair_count[u, d] += 1
            page_times[d].append(t)
            prior[u, d] = len(page_times[d])
            last[u], editor[d] = d, u
    truth = np.asarray(expected, np.float32)
    log_cols = [0, 1, 2, 6, 7, 8, 9]
    truth[:, log_cols] = np.log1p(truth[:, log_cols])
    np.testing.assert_allclose(x[rows, indices][:, cols].astype(np.float32), truth,
                               rtol=6e-4, atol=1e-6)
    print(split, "rows", len(ids), "checked candidate feature vectors", len(truth))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    for panel in parser.parse_args().splits:
        audit(panel)
