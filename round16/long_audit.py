"""Independent TGB rank and raw-event snapshot checks for complete long panels."""
import argparse

import numpy as np

from round7.run import metrics
from round13.ppr import reciprocal
from round15.audit import check_moments, reference
from round15.long import CONFIGS, predict
from round16.long import separate_roles
from round16.protocol import EXTRA, OUT, cutoffs, load


def panels(scores: np.ndarray, width: int) -> list[np.ndarray]:
    """Separate the two lists without counting the shared positive twice."""
    original = scores[:, :width]
    if scores.shape[1] == width:
        return [original]
    if scores.shape[1] != width + 100:
        raise ValueError("Unexpected combined panel")
    return [original, np.column_stack((scores[:, :1], scores[:, width:]))]


def role_counts(events: np.ndarray, rows: np.ndarray, ids: np.ndarray,
                mult: np.ndarray) -> None:
    """Count review destination labels lacking target-side history before the query."""
    source, target = events[:, :2].T
    never = np.iinfo(np.int64).max
    first = np.full(int(max(ids.max(), events[:, :2].max())) + 1, never, np.int64)
    np.minimum.at(first, target, events[:, 2])
    unique_src = np.unique(source)
    print("source, destination, intersection, original numeric loops",
          len(unique_src), np.count_nonzero(first != never),
          np.count_nonzero(first[unique_src] != never), np.count_nonzero(source == target))
    totals = np.zeros(5, np.int64)
    for start in range(0, len(rows), 8192):
        sl = slice(start, start+8192)
        times = events[rows[sl], 2]
        when = first[ids[sl]]
        missing = when[:, 1:101] == never
        cold = when >= times[:, None]
        totals += (missing.sum(), missing.sum(axis=1) @ mult[sl], cold[:, 0] @ mult[sl],
                   cold[:, 1:101].sum(axis=1) @ mult[sl], cold[:, 101:].sum(axis=1) @ mult[sl])
    print("official negatives never appearing as targets, unique and event-weighted",
          totals[:2].tolist())
    print("event-weighted unseen targets, positives, official and uniform negatives",
          totals[2:].tolist(), flush=True)


def audit(graph: str, paper: bool = False, roles: bool = False) -> None:
    if paper and graph != "coin":
        raise ValueError("Only coin uses batch-aligned history")
    if roles and graph != "review":
        raise ValueError("Only review uses the separated role diagnostic")
    events, rows, original, mult = load(graph)
    dest = OUT / graph
    cfg = CONFIGS[graph]
    width = original.shape[1]
    if paper:
        ids = original
        first = len(events)-int(mult.sum())
        stamp = cutoffs(np.ascontiguousarray(events[:, 2]), first, 2048)[rows-first]
    else:
        extra = np.load(dest / "uniform_ids.npy", mmap_mode="r")
        np.testing.assert_array_equal(extra[:, 0], original[:, 0])
        ids = np.column_stack((original, extra[:, 1:]))
        stamp = events[rows, 2]
    previous_flow = None
    if roles:
        role_counts(events, rows, ids, mult)
        events, ids, offset = separate_roles(events, ids)
        np.testing.assert_array_equal(events[rows, 1], ids[:, 0])
        previous_flow = np.load(dest / "test_flow.npy", mmap_mode="r")
        if np.any(events[:, 0] == events[:, 1]):
            raise ValueError("Disjoint node roles still contain loops")
    filename = "role_flow.npy" if roles else "paper_flow.npy" if paper else "test_flow.npy"
    flow = np.load(dest / filename, mmap_mode="r")
    if flow.dtype != np.float64 or flow.shape != (*ids.shape, 3):
        raise ValueError("Wrong flow dimensions")
    if not paper:
        old = EXTRA / graph
        sample = np.load(old / "test_rows.npy")
        index = np.load(old / "test_indices.npy")
        if index.shape != (4096,) or index.min() < 0 or index.max() >= len(rows):
            raise ValueError("Expected the recorded 4,096-event sample")
        np.testing.assert_array_equal(events[sample], events[rows[index]])
        np.testing.assert_array_equal(original[index], np.load(old / "test_ids.npy"))
        actual = flow[index]
        if roles:
            np.testing.assert_array_equal(ids[index, :width], original[index] + offset)
        else:
            previous = np.load(old / "test_flow.npy")
            np.testing.assert_allclose(actual[:, :width], previous, rtol=1e-10, atol=1e-50)
            np.testing.assert_array_equal(reciprocal(actual[:, :width, 0]), reciprocal(previous[..., 0]))
        # The prior implementation uses one column per event and no source sharing.
        expected = predict(events, sample, ids[index], cfg)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-50)
        for a, b in zip(panels(actual[..., 0], width), panels(expected[..., 0], width),
                        strict=True):
            np.testing.assert_array_equal(reciprocal(a), reciprocal(b))
        print(graph, "sample midranks verified for both panels", len(index),
              "max errors", np.abs(actual-expected).max(axis=(0, 1)).tolist(), flush=True)

    for i in (0, len(rows)//2, len(rows)-1):
        row = int(rows[i])
        if paper:
            # Rebuild the actual unmodified history before the batch. The query's
            # timestamp is used only to set the cutoff and a common decay factor.
            stop = int(np.searchsorted(events[:, 2], stamp[i], side="left"))
            query = events[row].copy()
            query[2] = stamp[i]
            expected = reference(np.vstack((events[:stop], query)), stop, ids[i], cfg)
        else:
            expected = reference(events, row, ids[i], cfg)
        np.testing.assert_allclose(flow[i], expected, rtol=1e-10, atol=1e-50)
        print(graph, "snapshot", i, "max errors", np.abs(flow[i]-expected).max(0).tolist(),
              flush=True)

    totals = np.zeros(1 if paper else 2)
    changes = np.zeros(2, np.int64)
    for start in range(0, len(rows), 16384):
        sl = slice(start, start + 16384)
        check_moments(flow[sl], cfg.restart * (ids[sl] == events[rows[sl], :1]))
        for k, scores in enumerate(panels(flow[sl, :, 0], width)):
            rr = metrics(graph, scores, mult[sl])
            totals[k] += np.sum(rr * mult[sl])
            if previous_flow is not None:
                baseline = panels(previous_flow[sl, :, 0], width)[k]
                changes[k] += mult[sl][rr != reciprocal(baseline)].sum()
    print(graph, "events", mult.sum(), "MRR", "paper" if paper else "official, uniform",
          (totals / mult.sum()).tolist(), flush=True)
    if roles:
        print("positive midrank changes relative to shared nodes", changes.tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=CONFIGS)
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--roles", action="store_true")
    args = parser.parse_args()
    audit(args.graph, args.paper, args.roles)
