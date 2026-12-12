"""Check the entire four-slot prefix and replay sampled eight-slot histories."""
import argparse

import numpy as np

from round7.data import SIZES, folder as prior
from round9.audit import Neighbor, Relations, neighbors, reference, update
from round9.prepare import folder as narrow
from round10.prepare import LIMIT, folder


def check_prefix(paths: np.ndarray, previous: np.ndarray) -> tuple[int, int]:
    """Compare every candidate to round 9 in small blocks and count extra evidence."""
    if (paths.ndim != 4 or paths.shape[2:] != (LIMIT, 16)
            or previous.shape != (*paths.shape[:2], 4, 16)
            or paths.dtype != np.uint8 or previous.dtype != np.uint8):
        raise ValueError("Invalid path panels")
    more = positives = 0
    for start in range(0, len(paths), 4096):
        x = paths[start:start + 4096]
        if not np.array_equal(x[:, :, :4], previous[start:start + len(x)]):
            raise AssertionError(f"Round 9 prefix changed in block starting at {start}")
        more += np.count_nonzero(x[:, :, 4, 0])
        positives += np.count_nonzero(x[:, 0, 4, 0])
    return more, positives


def expected_records(u: int, v: int, t: int, history: list[Neighbor], links: Relations,
                     incoming: np.ndarray, outgoing: np.ndarray) -> np.ndarray:
    """Apply the independent Python reference to one intermediary at a time."""
    expected = np.zeros((LIMIT, 16), dtype=np.uint8)
    slot = 0
    for rank, item in enumerate(history):
        # Source placeholders retain this item's original rank and are always skipped.
        isolated = [(u, 0, 0)] * rank + [item]
        record = reference(u, v, t, isolated, links, incoming, outgoing)[0]
        if record[0]:
            expected[slot] = record
            slot += 1
            if slot == LIMIT:
                break
    return expected


def check_panel(events: np.ndarray, rows: np.ndarray, ids: np.ndarray,
                paths: np.ndarray) -> tuple[int, int, int]:
    """Reconstruct positive and one rotating negative at up to 32 evenly spaced rows."""
    if (events.ndim != 2 or events.shape[1] != 3 or rows.ndim != 1 or not len(rows)
            or ids.ndim != 2 or ids.shape[0] != len(rows) or ids.shape[1] < 2
            or paths.shape != (*ids.shape, LIMIT, 16) or paths.dtype != np.uint8):
        raise ValueError("Invalid panel shape or path dtype")
    panel = np.linspace(0, len(rows) - 1, min(32, len(rows)), dtype=np.int64)
    query = rows[panel]
    if query.min() < 0 or query.max() >= len(events) or np.any(events[1:, 2] < events[:-1, 2]):
        raise ValueError("Invalid stream or queries")
    sources, positive, times = events[query].T
    columns = np.zeros((len(panel), 2), dtype=np.int64)
    columns[:, 1] = 1 + np.arange(len(panel)) % (ids.shape[1] - 1)
    targets = ids[panel[:, None], columns]
    if (not np.array_equal(targets[:, 0], positive) or np.any(targets[:, 1] == positive)
            or np.any(targets < 0)):
        raise ValueError("Sampled positive or negative does not match the panel")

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
    cursor = valid = extra = 0
    for q in np.argsort(stops):
        block = events[cursor:stops[q]]
        if len(block):
            incoming += np.bincount(block[:, 1], minlength=n)
            outgoing += np.bincount(block[:, 0], minlength=n)
            update(block, recent, links)
        cursor = stops[q]
        for j, col in enumerate(columns[q]):
            expected = expected_records(int(sources[q]), int(targets[q, j]), int(times[q]),
                                        histories[q], links, incoming, outgoing)
            np.testing.assert_array_equal(paths[panel[q], col], expected,
                                          err_msg=f"row {panel[q]} candidate {col}")
            valid += np.count_nonzero(expected[:, 0])
            extra += np.count_nonzero(expected[4:, 0])
    return len(panel), valid, extra


def audit(name: str, split: str) -> None:
    root = prior(name)
    events = np.load(root / "events.npy", mmap_mode="r")
    rows = np.load(root / f"{split}_rows.npy", mmap_mode="r")
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
    paths = np.load(folder(name) / f"{split}_paths.npy", mmap_mode="r")
    previous = np.load(narrow(name) / f"{split}_paths.npy", mmap_mode="r")
    more, positives = check_prefix(paths, previous)
    print(name, split, "prefix bytes", previous.nbytes, "extra support", more, "of", ids.size,
          "positive", positives, "of", len(ids), flush=True)
    n, valid, extra = check_panel(events, rows, ids, paths)
    print(name, split, "candidates", 2 * n, "valid paths", valid, "extra paths", extra,
          "bytes checked", n * 2 * LIMIT * 16, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=SIZES)
    parser.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    args = parser.parse_args()
    for split in args.splits:
        audit(args.name, split)
