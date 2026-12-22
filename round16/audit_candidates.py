"""Audit full test coverage, candidate membership and first destination times."""
import argparse
import json

import numpy as np

from round16.protocol import OUT, PUBLISHED, SEED, SMALL, TGB, digest, load

NEVER = np.iinfo(np.int64).max
BLOCK = 8192


def verify_events(events: np.ndarray, rows: np.ndarray, mult: np.ndarray, grouped: bool) -> None:
    """Independently match the uncompressed event suffix, including repeated triples."""
    start = len(events) - int(mult.sum())
    if (not 0 < start < len(events) or events[start-1, 2] >= events[start, 2]
            or np.any(events[1:, 2] < events[:-1, 2]) or rows.shape != mult.shape
            or np.any(mult < 1) or rows.min() < start or rows.max() >= len(events)):
        raise ValueError("Invalid test suffix or timestamps")
    if not grouped:
        if not np.all(mult == 1) or not np.array_equal(rows, np.arange(start, len(events))):
            raise ValueError("Expected one list per test event")
        return
    # The grouped TGB tables are ordered by timestamp, source, destination.
    # Pack source and destination in low-order digits of a relative time key.
    u, v, t = events[start:].T
    n = 1 + int(max(u.max(), v.max()))
    times = np.cumsum(np.r_[False, t[1:] != t[:-1]], dtype=np.int64)
    if (int(times[-1])+1) * n * n > NEVER:
        raise ValueError("Test panel key would overflow")
    keys = (times*n + u)*n + v
    wanted, weights = np.unique(keys, return_counts=True)
    if not np.array_equal(keys[rows-start], wanted) or not np.array_equal(mult, weights):
        raise ValueError("Grouped triples do not reconstruct the complete event stream")


def reference(events: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather earliest destination occurrences and all true (time, source, destination) keys."""
    n = int(events[:, :2].max()) + 1
    if events.min() < 0 or int(events[-1, 2])*n + n > NEVER:
        raise ValueError("Invalid endpoint or timestamp")
    first = np.full(n, NEVER, np.int64)
    np.minimum.at(first, events[:, 1], events[:, 2])
    u, v, t = events[rows].T
    _, index = np.unique(t.astype(np.int64)*n + u, return_inverse=True)
    group = index.ravel()
    # Each true triple is represented after verify_events, even for TGB.
    truth = np.unique(group*n + v)
    return first, group, truth


def inspect(queries: np.ndarray, ids: np.ndarray, mult: np.ndarray, first: np.ndarray,
            group: np.ndarray, truth: np.ndarray) -> dict:
    """Report weighted positions, affected events and unweighted lists per issue."""
    if (ids.dtype != np.int32 or ids.ndim != 2 or ids.shape[0] != len(queries)
            or ids.shape[1] < 2 or ids.min() < 0 or ids.max() >= len(first)
            or not np.array_equal(ids[:, 0], queries[:, 1])):
        raise ValueError("Invalid candidate panel")
    results = dict(negatives_per_list=ids.shape[1]-1,
                   negative_positions=int(mult.sum()) * (ids.shape[1]-1))
    multiple = np.bincount(truth // len(first)) > 1
    for i in range(0, len(ids), BLOCK):
        sl = slice(i, i+BLOCK)
        weights = mult[sl].astype(np.int64)
        neg = ids[sl, 1:]
        now = queries[sl, 2:3]
        first_times = first[neg]
        ordered = np.sort(neg, axis=1)
        # Count extra occurrences, not the number of distinct repeated values.
        repeats = (ordered[:, 1:] == ordered[:, :-1]).sum(1)
        exact = (neg == ids[sl, :1]).sum(1)
        simultaneous = exact.copy()
        g = group[sl]
        many = multiple[g]
        if many.any():
            keys = g[many, None] * len(first) + neg[many]
            hits = np.searchsorted(truth, keys).clip(max=len(truth)-1)
            simultaneous[many] = (truth[hits] == keys).sum(1)
        counts = {
            "repeated": repeats,
            "positive": exact,
            "other_simultaneous": simultaneous - exact,
            "simultaneous": simultaneous,
            "no_prior_destination": (first_times >= now).sum(1),
            "first_at_query": (first_times == now).sum(1),
            "first_later": ((first_times > now) & (first_times != NEVER)).sum(1),
            "never_destination": (first_times == NEVER).sum(1),
        }
        for key, values in counts.items():
            item = results.setdefault(key, dict(positions=0, events=0, lists=0))
            item["positions"] += int(weights @ values)
            item["events"] += int(weights @ (values > 0))
            item["lists"] += int(np.count_nonzero(values))
    return results


def audit(name: str) -> dict:
    events, rows, old, mult = load(name)
    dest = OUT / name
    new = np.load(dest / "uniform_ids.npy", mmap_mode="r")
    meta = json.loads((dest / "uniform.json").read_text())
    if (new.shape != (len(rows), 101) or meta["name"] != name or meta["seed"] != SEED
            or meta["events"] != int(mult.sum()) or meta["queries"] != len(rows)
            or meta["negatives"] != 100 or meta["history"] != digest(events)
            or meta["rows"] != digest(rows) or meta["original"] != digest(old)
            or meta["ids"] != digest(new)):
        raise ValueError(f"Stored provenance differs for {name}")
    verify_events(events, rows, mult, name in TGB)
    refs = reference(events, rows)
    queries = events[rows]
    original = inspect(queries, old, mult, *refs)
    uniform = inspect(queries, new, mult, *refs)
    for issue in ("simultaneous", "no_prior_destination", "repeated"):
        if uniform[issue]["positions"]:
            raise ValueError(f"{name} uniform candidates failed {issue}")
    info = dict(name=name, events=int(mult.sum()), queries=len(rows), seed=SEED,
                original_source="local_CRAFT" if name in SMALL else "released",
                complete_suffix=True, fingerprints_match=True,
                uniform_strict_history=True, original=original, uniform=uniform)
    path = dest / "candidates_check.json"
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    tmp.replace(path)
    print(name, info["events"], "uniform verified", uniform["negative_positions"],
          "original without prior destination", original["no_prior_destination"], flush=True)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*", metavar="GRAPH")
    args = parser.parse_args()
    if set(args.graphs) - set(PUBLISHED):
        parser.error("Unknown graph name")
    for graph in args.graphs or PUBLISHED:
        audit(graph)
