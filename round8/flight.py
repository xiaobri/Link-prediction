"""Post hoc Flight analysis only. Derive first-contact status from raw events."""
import numpy as np

from round7.data import folder as prior
from round7.report import interval
from round8.prepare import folder


def novelty(events: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use earliest timestamps, including for duplicate rows in the earliest bucket."""
    n = int(events[:, :2].max()) + 1
    if n > 20000:
        raise ValueError("This dense audit is only for the Flight graph")
    never = np.iinfo(np.int32).max
    earliest = np.full((n, n), never, np.int32)
    for i in range(0, len(events), 1000000):
        src, dst, time = events[i:i+1000000].T
        np.minimum.at(earliest, (src, dst), time)
    u, v, t = events[rows].T
    first = earliest[u, v] == t
    reverse_seen = earliest[v, u] < t
    node_time = np.minimum(earliest.min(0), earliest.min(1))
    endpoints_known = (node_time[u] < t) & (node_time[v] < t)
    return first, reverse_seen, endpoints_known


def analyze() -> None:
    old, root = prior("flight"), folder("flight")
    events = np.load(old / "events.npy", mmap_mode="r")
    rows = np.load(old / "test_rows.npy")
    mult = np.load(old / "test_mult.npy").astype(np.float64)
    first, reverse, known = novelty(events, rows)
    x = np.load(root / "test_x.npy", mmap_mode="r")
    np.testing.assert_array_equal(first, x[:, 0, 21] == 0)
    np.testing.assert_array_equal(reverse, x[:, 0, 22] == 1)
    times = events[rows, 2].astype(np.int64)
    blocks = (times - times[0] + 43200) // 86400
    means = {}
    for path, key in [(old, "temporal"), (root, "static"), (root, "adaptive")]:
        means[key] = np.mean([np.load(path / f"{key}_{s}_test.npy") for s in range(5)], axis=0)
    gain = means["adaptive"] - means["temporal"]
    total = np.dot(mult, gain)
    for desc, mask in [("first", first), ("repeat", ~first), ("first with reverse", first & reverse),
                       ("both directions new", first & ~reverse), ("first known endpoints", first & known),
                       ("first new endpoint", first & ~known)]:
        if not mask.any():
            print(desc, "empty")
            continue
        w = mult[mask]
        print(desc, int(w.sum()), "events", int(mask.sum()), "unique triples",
              {k: float(np.average(v[mask], weights=w)) for k, v in means.items()})
        print("delta", np.average(gain[mask], weights=w), "95% interval",
              interval(gain[mask], blocks[mask], w), "fraction of total gain",
              np.dot(w, gain[mask]) / total if total else None)


if __name__ == "__main__":
    analyze()
