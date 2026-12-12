"""Independently reconstruct all 40 new features on a deterministic query sample."""
import argparse

import numpy as np

from round6.data import DIGESTS, folder


def context(events: np.ndarray) -> np.ndarray:
    """For each event find the last rows of its user's three prior time buckets."""
    order = np.argsort(events[:, 0], kind="stable")
    a = events[order]
    start = (np.diff(a[:, 0]) != 0) | (np.diff(a[:, 2]) != 0)
    cuts = np.r_[0, np.flatnonzero(start)+1, len(a)]
    last = order[cuts[1:]-1]
    prev = np.full((len(events), 3), -1, np.int64)
    for h in (1, 2, 3):
        prior = np.full(len(last), -1, np.int64)
        prior[h:] = np.where(events[last[h:], 0] == events[last[:-h], 0], last[:-h], -1)
        prev[order, h-1] = np.repeat(prior, np.diff(cuts))
    return prev


def block_slice(values: np.ndarray, key: int) -> slice:
    return slice(np.searchsorted(values, key), np.searchsorted(values, key, side="right"))


def transition_stats(ix: np.ndarray, dst: int, q: int, e: np.ndarray, old: np.ndarray,
                     gap: np.ndarray, keys: np.ndarray) -> list[float]:
    dt = gap[q]
    dists = np.abs(gap[ix]-dt)
    hit = e[ix, 1] == dst
    if not np.any(hit):
        return [0.] * 16
    same = ix[hit]
    diff = dists[hit]
    close = diff <= 2
    two = (old[q, 1] >= 0) & (keys[same, 1] == keys[q, 1])
    three = two & (old[q, 2] >= 0) & (keys[same, 2] == keys[q, 2])
    last_gap = gap[old[q, 0]]
    before = gap[old[same, 0]]
    pair = close & (last_gap > 0) & (before > 0) & (np.abs(before-last_gap) <= 2)
    elapsed = e[q, 2] - e[same, 2]
    metrics = [len(same), (diff == 0).sum(), close.sum(), (diff <= max(5, dt//20)).sum(),
               two.sum(), three.sum(), (close & two).sum(), (close & three).sum(),
               pair.sum(), (elapsed <= 86400).sum(), elapsed[-1], diff.min(), diff[-1],
               elapsed[close][-1] if close.any() else 0]
    return list(np.log1p(metrics)) + [hit.mean(), close.sum()/max(1, (dists <= 2).sum())]


def audit(name: str, split: str) -> None:
    root = folder(name)
    e = np.load(root / "events.npy")
    old = context(e)
    keys = np.where(old >= 0, e[old, 1], -1)
    gap = np.where(old[:, 0] >= 0, e[:, 2]-e[old[:, 0], 2], -1)
    moves = np.flatnonzero(gap > 0)
    by_src = moves[np.argsort(e[moves, 0], kind="stable")]
    by_item = moves[np.argsort(keys[moves, 0], kind="stable")]
    srcs, items = e[by_src, 0], keys[by_item, 0]
    rows = np.load(root / f"{split}_rows.npy")
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
    x = np.load(root / f"{split}_patterns.npy", mmap_mode="r")
    for i in np.linspace(0, len(rows)-1, 512, dtype=int):
        q = rows[i]
        u, _, t = e[q]
        target = keys[q, 0]
        history = by_src[block_slice(srcs, u)]
        history = history[:np.searchsorted(e[history, 2], t)][-1024:]
        outgoing = by_item[block_slice(items, target)]
        outgoing = outgoing[:np.searchsorted(e[outgoing, 2], t)][-4096:]
        own = history[keys[history, 0] == target]
        dt = gap[q]
        for k in (0, 1, int(i % (ids[i] >= 0).sum())):
            dst = ids[i, k]
            relevant = history[e[history, 1] == dst]
            diff = np.abs(dt-gap[relevant])
            daytime = (t-e[relevant, 2]) % 86400
            extra = [len(relevant), (diff <= 2).sum(), (diff <= max(5, dt//20)).sum(),
                     (np.minimum(daytime, 86400-daytime) <= 1800).sum()]
            expected = []
            for ix in (outgoing, own):
                expected.extend(transition_stats(ix, dst, q, e, old, gap, keys))
                extra.extend([len(ix), (np.abs(dt-gap[ix]) <= 2).sum()])
            expected.extend(np.log1p(extra))
            np.testing.assert_allclose(x[i, k].astype(np.float32), expected, rtol=6e-4, atol=1e-6,
                                       equal_nan=False, err_msg=f"{name} {split} row {i} col {k}")
    print(name, split, "all 40 features checked on 512 queries")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=DIGESTS)
    p.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    args = p.parse_args()
    for panel in args.splits:
        audit(args.name, panel)
