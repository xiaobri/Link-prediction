"""Expand the five CRAFT-style test panels in round 15 to every held-out event."""
import argparse
import json
from pathlib import Path

import numpy as np

from round5.data import ROOT
from round15.small import EXPECTED, HASHES, OUT as SOURCE, bounds, candidates, validate
from round15.validation import save

OUT = ROOT / "runs/round16"
SEED = 2
NEGATIVES = 100


def full_test(events: np.ndarray, negatives: int = NEGATIVES) -> tuple[np.ndarray, np.ndarray]:
    """Use the same destination catalog and random draws as the sampled panels."""
    _, start = bounds(events)
    return candidates(events, start, len(events), seed=SEED, size=len(events) - start,
                      negatives=negatives)


def audit(events: np.ndarray, rows: np.ndarray, ids: np.ndarray,
          negatives: int = NEGATIVES) -> None:
    """Check every negative against the simultaneous undirected adjacency in chunks."""
    _, start = bounds(events)
    test = events[start:]
    if (rows.dtype != np.int64 or not np.array_equal(rows, np.arange(start, len(events)))
            or ids.dtype != np.int32 or ids.shape != (len(test), negatives + 1)
            or not np.array_equal(ids[:, 0], test[:, 1])):
        raise ValueError("Incomplete or misaligned test panel")

    n = int(events[:, :2].max()) + 1
    catalog = np.zeros(n, dtype=bool)
    catalog[events[:, 1]] = True
    # Use timestamp indices so the keys remain in int64 even on Reddit's ms clock.
    group = np.cumsum(np.r_[False, np.diff(test[:, 2]) != 0], dtype=np.int64)
    u, v = test[:, :2].T
    forward, reverse = (group * n + u) * n, (group * n + v) * n
    blocked = np.unique(np.r_[forward + v, reverse + u])
    for i in range(0, len(rows), 4096):
        chunk = ids[i:i+4096, 1:]
        if (chunk.min() < 0 or chunk.max() >= n or not catalog[chunk].all()
                or np.any(np.diff(np.sort(chunk, axis=1), axis=1) == 0)):
            raise ValueError("Invalid or repeated negative destination")
        keys = forward[i:i+len(chunk), None] + chunk
        pos = np.searchsorted(blocked, keys).clip(max=len(blocked) - 1)
        if np.any(blocked[pos] == keys):
            raise ValueError("Negative is a simultaneous neighbor of the source")


def prepare(name: str, dest: Path) -> None:
    """Reuse the verified stream in round15-extra and check its original sample."""
    source = SOURCE / name
    events = np.load(source / "events.npy", mmap_mode="r")
    meta = json.loads((source / "stream.json").read_text())
    if (meta["sha256"] != HASHES[name] or meta["rows"] != len(events)
            or meta["ticks_per_second"] != (1000 if name == "Reddit" else 1)
            or meta["repeat"] != validate(name, events)
            or (meta["train_end"], meta["val_end"]) != bounds(events)):
        raise ValueError(f"Inconsistent stream metadata for {name}")
    rows, ids = full_test(events)
    audit(events, rows, ids)

    sample = np.load(source / "test_rows.npy")
    positions = sample - rows[0]
    if (sample.shape != (4096,) or np.any(np.diff(sample) <= 0)
            or positions.min() < 0 or positions.max() >= len(rows)):
        raise ValueError("Unexpected round 15 test sample")
    np.testing.assert_array_equal(ids[positions], np.load(source / "test_ids.npy"))

    dest.mkdir(parents=True, exist_ok=True)
    for key, data in (("test_rows", rows), ("test_ids", ids)):
        path = dest / f"{key}.npy"
        if path.exists():
            np.testing.assert_array_equal(np.load(path, mmap_mode="r"), data)
        else:
            save(path, data)
    print(name, "local_CRAFT", ids.shape, "round 15 rows matched", len(sample), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(EXPECTED))
    for graph in parser.parse_args().graphs:
        prepare(graph, OUT / graph)
