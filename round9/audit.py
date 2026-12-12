"""Recompute every path byte for sampled candidates from strict event prefixes."""
import argparse
import math

import numpy as np

# Each neighbor is (node, edge count, last timestamp). Relations are indexed
# by destination, then predecessor, and store direct and transition counts/times.
Neighbor = tuple[int, int, int]
Relations = dict[int, dict[int, list[int]]]


def neighbors(events: np.ndarray, sources: np.ndarray, stops: np.ndarray,
              n_nodes: int) -> list[list[Neighbor]]:
    """Find the most recent occurrence of each distinct target by reverse lookup."""
    sampled = np.zeros(n_nodes, dtype=bool)
    sampled[sources] = True
    rows = np.flatnonzero(sampled[events[:, 0]])
    src = events[rows, 0]
    by_source = {u: rows[src == u] for u in np.unique(sources)}
    result = []
    for u, stop in zip(sources, stops):
        indices = by_source[u]
        prior = events[indices[:np.searchsorted(indices, stop)]][::-1]
        nodes, first, counts = np.unique(prior[:, 1], return_index=True, return_counts=True)
        result.append([(int(nodes[i]), int(counts[i]), int(prior[first[i], 2]))
                       for i in np.argsort(first)[:16]])
    return result


def update(events: np.ndarray, recent: list[list[int] | None], links: Relations) -> None:
    """Count only requested directed relations, preserving file order within ties."""
    for start in range(0, len(events), 1 << 18):
        src, dst, times = events[start:start + (1 << 18)].T
        for u, v, t in zip(src.tolist(), dst.tolist(), times.tolist()):
            previous = recent[u]
            if previous is None:
                previous = recent[u] = []
            wanted = links.get(v)
            if wanted:
                edge = wanted.get(u)
                if edge is not None:
                    edge[0] += 1
                    edge[1] = t
                for h in previous:
                    # The table never contains a transition from v to itself.
                    transition = wanted.get(h)
                    if transition is not None:
                        transition[2] += 1
                        transition[3] = t
            if v in previous:
                previous.remove(v)
            elif len(previous) == 8:
                previous.pop(0)
            previous.append(v)


def reference(u: int, v: int, t: int, history: list[Neighbor], links: Relations,
              incoming: np.ndarray, outgoing: np.ndarray) -> np.ndarray:
    """Encode the first four supported paths. Ranks include skipped neighbors."""
    result = np.zeros((4, 16), dtype=np.uint8)
    slot = 0
    for rank, (h, count, last) in enumerate(history, 1):
        if h == u or h == v:
            continue
        f, tf, a, ta = links[v][h]
        r, tr, b, tb = links[h][v]
        if not (f or r or a or b):
            continue
        degree_product = int(incoming[h]) * int(incoming[v])
        strength = 1000 * (a + b) / math.sqrt(degree_product) if degree_product else 0
        latest = max(time for n, time in ((f, tf), (r, tr), (a, ta), (b, tb)) if n)
        values = (rank, count, t - last, int(incoming[h]), int(outgoing[h]),
                  f, t - tf if f else 0, r, t - tr if r else 0,
                  a, t - ta if a else 0, b, t - tb if b else 0, strength, abs(last - latest))
        result[slot, 0] = 255
        result[slot, 1:] = [min(255, int(12 * math.log1p(x) + 0.5)) for x in values]
        slot += 1
        if slot == 4:
            break
    return result


def check_panel(events: np.ndarray, rows: np.ndarray, ids: np.ndarray,
                paths: np.ndarray) -> tuple[int, int]:
    """Check up to 32 spaced queries, each with its positive and a rotating negative."""
    if (events.ndim != 2 or events.shape[1] != 3 or rows.ndim != 1 or not len(rows)
            or ids.ndim != 2 or ids.shape[0] != len(rows) or ids.shape[1] < 2
            or paths.shape != (*ids.shape, 4, 16) or paths.dtype != np.uint8):
        raise ValueError("Invalid panel shape or path dtype")
    panel = np.linspace(0, len(rows) - 1, min(32, len(rows)), dtype=np.int64)
    query = rows[panel]
    if query.min() < 0 or query.max() >= len(events):
        raise ValueError("Query row outside the event stream")
    if np.any(events[1:, 2] < events[:-1, 2]):
        raise ValueError("Unsorted event stream")
    sources, positive, times = events[query].T
    columns = np.zeros((len(panel), 2), dtype=np.int64)
    columns[:, 1] = 1 + np.arange(len(panel)) % (ids.shape[1] - 1)
    targets = ids[panel[:, None], columns]
    if (not np.array_equal(targets[:, 0], positive) or np.any(targets[:, 1] == positive)
            or np.any(targets < 0)):
        raise ValueError("Sampled positive or negative does not match the panel")

    # Exclude the entire timestamp, including rows before the sampled query.
    stops = np.searchsorted(events[:, 2], times, side="left")
    n = max(int(events[:, :2].max()), int(targets.max())) + 1
    histories = neighbors(events[:stops.max()], sources, stops, n)
    links: Relations = {}
    for u, history, candidates in zip(sources, histories, targets):
        for v in candidates.tolist():
            for h, _, _ in history:
                if h != u and h != v:
                    links.setdefault(v, {})[h] = [0] * 4
                    links.setdefault(h, {})[v] = [0] * 4

    incoming = np.zeros(n, dtype=np.int64)
    outgoing = np.zeros(n, dtype=np.int64)
    recent = [None] * n
    cursor = valid = 0
    for q in np.argsort(stops):
        block = events[cursor:stops[q]]
        if len(block):
            incoming += np.bincount(block[:, 1], minlength=n)
            outgoing += np.bincount(block[:, 0], minlength=n)
            update(block, recent, links)
        cursor = stops[q]
        for j, col in enumerate(columns[q]):
            expected = reference(int(sources[q]), int(targets[q, j]), int(times[q]),
                                 histories[q], links, incoming, outgoing)
            actual = paths[panel[q], col]
            if np.any(actual != expected):
                slot, k = np.argwhere(actual != expected)[0]
                raise AssertionError(f"panel row {panel[q]}, event {query[q]}, candidate {col}, "
                                     f"path {slot}, feature {k}: got {actual[slot, k]}, "
                                     f"expected {expected[slot, k]}")
            valid += np.count_nonzero(expected[:, 0])
    return len(panel), valid


def audit(name: str, split: str) -> None:
    from round5.data import ROOT
    from round7.data import folder

    root = folder(name)
    events = np.load(root / "events.npy", mmap_mode="r")
    rows = np.load(root / f"{split}_rows.npy", mmap_mode="r")
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
    paths = np.load(ROOT / "runs/round9" / name / f"{split}_paths.npy", mmap_mode="r")
    n, valid = check_panel(events, rows, ids, paths)
    print(name, split, "queries", n, "candidates", 2 * n, "valid paths", valid,
          "bytes checked", n * 2 * 4 * 16, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["review", "coin", "flight"])
    parser.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    args = parser.parse_args()
    for split in args.splits:
        audit(args.name, split)
