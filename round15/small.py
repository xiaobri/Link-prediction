"""Sample chronological panels for five recurrent graphs with CRAFT-style negatives."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from round5.data import ROOT
from round15.validation import save

OUT = ROOT / "runs/round15-extra"
SOURCES = OUT / "sources"
# Events, distinct times, endpoint or union sizes from Fei et al., Table 4.
EXPECTED = {
    "Wikipedia": (157474, 152757, (8227, 1000)),
    "Reddit": (672447, 669065, (10000, 984)),
    "LastFM": (1293103, 1283614, (980, 1000)),
    "UCI": (59835, 58911, (1899,)),
    "Flights": (1927145, 122, (13169,)),
}
HASHES = {
    "Wikipedia": "a6b73e09c0d1e5b9db11e7e7aa416f2e87838a745273e0446a79952cf4cfae09",
    "Reddit": "6b86be2f57c826b36ad2393eb482dc155fb4c1bf62d1074371e6a9e95b42314c",
    "LastFM": "06a917ae03dbd66447616225452f7d610bb6cb2603ea7ee5ef44ddc55044be07",
    "Flights": "7cbc85f0416ed64bc694a2e6579c9260eb40d638ecda3c64d18bc5f3266500c5",
    "UCI": "1afae3492224f7ec89d413b8e3ab3bd309f39054250774062df9c21f1f09570f",
}


def check(path: Path, name: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    if digest.hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected data version for {name}")


def jodie(name: str) -> np.ndarray:
    path = ROOT / "data/jodie" / f"{name.lower()}.csv"
    check(path, name)
    source_count = EXPECTED[name][2][0]
    units = 1000 if name == "Reddit" else 1
    events = np.empty((EXPECTED[name][0], 3), np.int64 if units > 1 else np.int32)
    with path.open("rb") as stream:
        next(stream)
        for i, line in enumerate(stream):
            u, v, timestamp, _ = line.split(b",", 3)
            tick = float(timestamp) * units
            if abs(tick - round(tick)) > 1e-5:
                raise ValueError("Lossy timestamp conversion")
            events[i] = int(u)+1, int(v)+1+source_count, round(tick)
    if i+1 != len(events):
        raise ValueError("Wrong row count")
    return events


def homogeneous(name: str) -> np.ndarray:
    import pandas as pd

    path = SOURCES / ("ml_uci.csv" if name == "UCI" else "taser.zip")
    check(path, name)
    if name == "Flights":
        with zipfile.ZipFile(path) as archive:
            with archive.open("Flight/covid_20200301_20200630.csv") as f:
                raw = pd.read_csv(f)[["u", "v", "timestamp"]].to_numpy(copy=True)
        np.testing.assert_array_equal(np.unique(raw[:, 2]), np.arange(122))
        raw[:, :2] += 1
        raw[:, 2] *= 86400
    else:
        raw = pd.read_csv(path)[["u", "i", "ts"]].to_numpy()
    events = np.ascontiguousarray(raw, dtype=np.int32)
    np.testing.assert_array_equal(events, raw)
    return events


def validate(name: str, events: np.ndarray) -> float:
    size, distinct, nodes = EXPECTED[name]
    if (events.shape != (size, 3) or events.min() < 0 or np.any(np.diff(events[:, 2]) < 0)
            or len(np.unique(events[:, 2])) != distinct):
        raise ValueError("Inconsistent event stream")
    endpoints = tuple(len(np.unique(events[:, k])) for k in (0, 1))
    if ((len(nodes) == 2 and endpoints != nodes)
            or not np.array_equal(np.unique(events[:, :2]), np.arange(1, sum(nodes)+1))):
        raise ValueError("Inconsistent node IDs")
    key = events[:, 0].astype(np.int64) * (sum(nodes)+1) + events[:, 1]
    _, first, index = np.unique(key, return_index=True, return_inverse=True)
    return float(np.mean(events[first[index.ravel()], 2] < events[:, 2]))


def bounds(events: np.ndarray) -> tuple[int, int]:
    times = events[:, 2]
    cut = np.quantile(times, [1-.15-.15, 1-.15])
    a, b = map(int, np.searchsorted(times, cut, side="right"))
    if not 0 < a < b < len(times) or any(times[k] <= times[k-1] for k in (a, b)):
        raise ValueError("Missing split or timestamp crosses a boundary")
    return a, b


def candidates(events: np.ndarray, start: int, stop: int, seed: int,
               size: int = 4096, negatives: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Replay every RNG draw before taking the sampled positions, as in CRAFT."""
    if (not 0 <= start < stop <= len(events) or size < 1 or negatives < 1
            or any(0 < k < len(events) and events[k-1, 2] >= events[k, 2]
                   for k in (start, stop))):
        raise ValueError("Invalid split or sample size")
    part = events[start:stop]
    offsets = np.sort(np.random.default_rng(1500+seed).choice(
        len(part), min(len(part), size), replace=False))
    ids = np.empty((len(offsets), negatives+1), np.int32)
    ids[:, 0] = part[offsets, 1]
    catalog = np.unique(events[:, 1])
    n = int(events[:, :2].max()) + 1
    # CRAFT excludes all same-time undirected neighbors, even for directed data.
    # Keep distinct exclusions intersecting the destination catalog per (t, u).
    u, v, t = part.astype(np.int64).T
    _, index = np.unique(np.r_[t*n+u, t*n+v], return_inverse=True)
    index = index.ravel()
    adjacent = np.r_[v, u]
    mask = np.isin(adjacent, catalog)
    pairs = np.unique(index[mask]*n + adjacent[mask])
    counts = np.bincount(pairs // n, minlength=index.max()+1)
    ends = counts.cumsum()
    counts = counts[index[:len(part)]]
    ends = ends[index[:len(part)]]
    rng = np.random.RandomState(seed)
    j = 0
    for i, blocked in enumerate(counts):
        available = len(catalog) - int(blocked)
        choice = rng.choice(available, size=negatives, replace=available < negatives)
        if j < len(offsets) and i == offsets[j]:
            forbidden = pairs[ends[i]-blocked:ends[i]] % n
            pool = np.setdiff1d(catalog, forbidden, assume_unique=True)
            ids[j, 1:] = pool[choice]
            j += 1
    if j != len(ids) or np.any(ids[:, 1:] == ids[:, :1]):
        raise ValueError("Invalid candidate list")
    return offsets.astype(np.int64) + start, ids


def prepare(name: str) -> None:
    events = jodie(name) if len(EXPECTED[name][2]) == 2 else homogeneous(name)
    repeat = validate(name, events)
    a, b = bounds(events)
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "events.npy", events)
    meta = dict(train_end=a, val_end=b, rows=len(events), repeat=repeat,
                ticks_per_second=1000 if name == "Reddit" else 1, sha256=HASHES[name])
    (dest / "stream.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(name, meta, flush=True)
    for split, lo, hi, seed in (("val", a, b, 1), ("test", b, len(events), 2)):
        rows, ids = candidates(events, lo, hi, seed)
        if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
            raise ValueError("Expected distinct negative samples")
        save(dest / f"{split}_rows.npy", rows)
        save(dest / f"{split}_ids.npy", ids)
        print(name, split, ids.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(EXPECTED))
    for graph in parser.parse_args().graphs:
        prepare(graph)
