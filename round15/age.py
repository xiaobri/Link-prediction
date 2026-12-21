"""Strict-history endpoint age gate for the same two frozen branches."""
import argparse
import os
from pathlib import Path

import numpy as np

GRAPHS = ("Flickr", "YouTube", "GoogleLocal")
RECENT = 20
CHUNK = 8192


def _incident(events: np.ndarray, first: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return endpoint, time and mean of the last RECENT timestamps after each arrival."""
    nodes = events[:, :2].ravel()
    times = np.repeat(events[:, 2].astype(np.int64) - first, 2)
    loops = events[:, 0] == events[:, 1]
    if loops.any():
        keep = np.ones(len(nodes), dtype=bool)
        keep[1::2] = ~loops
        nodes, times = nodes[keep], times[keep]

    # Stable grouping keeps incident events chronological, including repeated edges.
    order = np.argsort(nodes, kind="stable")
    ordered = nodes[order]
    end = np.arange(1, len(nodes) + 1)
    begin = np.zeros(len(nodes), dtype=np.int64)
    begin[1:] = np.where(ordered[1:] != ordered[:-1], end[:-1], 0)
    np.maximum.accumulate(begin, out=begin)
    np.maximum(begin, end - RECENT, out=begin)
    total = np.empty(len(nodes) + 1, dtype=np.int64)
    total[0] = 0
    np.cumsum(times[order], out=total[1:])
    centers = np.empty(len(nodes), dtype=np.float64)
    centers[order] = (total[1:] - total[begin]) / (end - begin)
    return nodes, times, centers


def weights(events: np.ndarray, rows: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Return temporal weights for each candidate, preserving order and duplicates.

    Input events are chronologically sorted integer (source, destination, time)
    rows with compact nonnegative node IDs. Each row of ids is a query list.
    The first position has no special treatment.
    """
    if (events.ndim != 2 or events.shape[1] != 3 or rows.ndim != 1
            or ids.ndim != 2 or len(ids) != len(rows) or ids.shape[1] == 0
            or any(a.dtype.kind not in "iu" for a in (events, rows, ids))):
        raise ValueError("Expected integer events, query rows and candidate lists")
    if np.any(events[1:, 2] < events[:-1, 2]) or np.any(events[:, :2] < 0):
        raise ValueError("Expected sorted times and nonnegative node IDs")
    output = np.zeros(ids.shape, dtype=np.float32)
    if not len(rows):
        return output
    if rows.min() < 0 or rows.max() >= len(events) or ids.min() < 0:
        raise ValueError("Invalid row index or candidate ID")

    first = int(events[0, 2])
    query_times = events[rows, 2].astype(np.int64) - first
    before = int(np.searchsorted(events[:, 2], events[rows.max(), 2], side="left"))
    if not before:
        return output
    nodes, times, centers = _incident(events[:before], first)
    sources = events[rows, 0]
    largest = int(max(nodes.max(), ids.max(), sources.max()))
    latest = np.full(largest + 1, -np.inf)
    order = np.argsort(query_times, kind="stable")
    timestamps, starts = np.unique(query_times[order], return_index=True)
    cuts = np.searchsorted(times, timestamps, side="left")
    active, center_sum, left = 0, 0., 0
    for t, start, stop, right in zip(timestamps, starts, np.r_[starts[1:], len(rows)],
                                     cuts, strict=True):
        if right > left:
            # Means of trailing timestamps are nondecreasing for each node.
            # Only occurrences strictly before this timestamp are exposed.
            touched = np.unique(nodes[left:right])
            old = latest[touched]
            known = np.isfinite(old)
            active += len(touched) - int(known.sum())
            np.maximum.at(latest, nodes[left:right], centers[left:right])
            center_sum += latest[touched].sum() - old[known].sum()
            left = right
        if not active:
            continue
        scale = t - center_sum / active
        if not (np.isfinite(scale) and scale > 0):
            raise ValueError("Invalid strictly historical time scale")
        for i in range(start, stop, CHUNK):
            pos = order[i:min(i + CHUNK, stop)]
            src = np.exp(1. + (latest[sources[pos]] - t) / scale)
            dst = np.exp(1. + (latest[ids[pos]] - t) / scale)
            q = .5 * (src[:, None] + dst)
            output[pos] = q / (1. + q)
    return output


def run(root: Path, graph: str, split: str) -> None:
    stream = root / "runs/round7" / graph
    out = root / "runs/round15" / graph
    inputs = out if split == "val" else stream
    events = np.load(stream / "events.npy", mmap_mode="r")
    rows = np.load(inputs / f"{split}_rows.npy", mmap_mode="r")
    ids = np.load(inputs / f"{split}_ids.npy", mmap_mode="r")
    if ids.shape != (len(rows), 101) or not np.array_equal(ids[:, 0], events[rows, 1]):
        raise ValueError("Misaligned evaluation panel")
    result = weights(events, rows, ids)
    if not np.isfinite(result).all() or result.min() < 0 or result.max() >= 1:
        raise ValueError("Invalid temporal weights")
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{split}_age.npy"
    tmp = dst.with_suffix(".tmp.npy")
    np.save(tmp, result)
    tmp.replace(dst)
    print(graph, split, result.shape, "min/mean/max", result.min(), result.mean(dtype=np.float64),
          result.max(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=GRAPHS)
    parser.add_argument("--split", choices=("val", "test", "both"), default="both")
    args = parser.parse_args()
    for name in args.graphs:
        for label in (("val", "test") if args.split == "both" else (args.split,)):
            run(Path(os.environ["LP_ROOT"]), name, label)
