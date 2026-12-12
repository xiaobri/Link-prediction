"""TGB v1 supplementary link tasks with the default full negative files."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from round5.data import ROOT, NegativeReader, boundaries

DIGESTS = {
    "lastfm": "d357dda9343701a2852a845460dfb93b34238f6e9fa2c76b0f0b15e4b50dd125",
    "subreddit": "4ca9bf6a348ef4973d140b8f57baac8be49dddf967ccff30d1455326ca8c3c04",
}


def folder(name: str) -> Path:
    return ROOT / "runs" / "round6" / name


def read_stream(z: zipfile.ZipFile, name: str) -> np.ndarray:
    with z.open(f"tgbl-{name}_edgelist.csv") as f:
        df = pd.read_csv(f, skiprows=1, header=None, usecols=[0, 1, 2])
    # Match LinkPropPredDataset.pre_process, including truncation before the split.
    raw = df.to_numpy()
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() >= 2**31:
        raise ValueError("Invalid IDs or timestamps")
    x = np.ascontiguousarray(raw, dtype=np.int32)
    if not np.array_equal(x[:, :2], raw[:, :2]):
        raise ValueError("Non-integer ID")
    x[:, 1] += x[:, 0].max() + 1
    return x


def check_catalog(rows: np.ndarray, ids: np.ndarray, base: int, m: int) -> None:
    """Verify positive, unique negatives, and exclusion of other simultaneous positives."""
    np.testing.assert_array_equal(ids[:, 0], rows[:, 1])
    if np.any((ids != -1) & ((ids < base) | (ids >= base + m))):
        raise ValueError("Out-of-range destination")
    for i in range(0, len(rows), 2048):
        part = ids[i:i+2048]
        order = np.sort(part, axis=1)
        if np.any((order[:, :-1] == order[:, 1:]) & (order[:, 1:] >= 0)):
            raise ValueError("Duplicate candidate")
        if np.any((part[:, :-1] < 0) & (part[:, 1:] >= 0)):
            raise ValueError("Padding in middle of list")
    short = np.flatnonzero((ids >= 0).sum(1) != m)
    t = rows[:, 2]
    for i in short:
        u, d, time = rows[i]
        same = rows[np.searchsorted(t, time):np.searchsorted(t, time, side="right")]
        excluded = set(same[same[:, 0] == u, 1]) - {d}
        if set(range(base, base+m)).difference(ids[i]) != excluded:
            raise ValueError(f"Unexpected omissions at {i}")
    both = np.flatnonzero(t[1:] == t[:-1])
    for i in np.unique(np.r_[both, both+1]):
        u, d, time = rows[i]
        same = rows[np.searchsorted(t, time):np.searchsorted(t, time, side="right")]
        if any(other in ids[i, 1:] for other in same[same[:, 0] == u, 1] if other != d):
            raise ValueError("Simultaneous positive in negatives")


def extract(name: str, split: str) -> None:
    from tgb.linkproppred.negative_sampler import NegativeEdgeSampler
    root = folder(name)
    root.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "data" / "tgb" / f"tgbl-{name}.zip"
    h = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != DIGESTS[name]:
        raise ValueError(f"Wrong archive for {name}")
    with zipfile.ZipFile(archive) as z:
        e = read_stream(z, name)
        a, b = boundaries(e[:, 2])
        n = int(e[:, 0].max()) + 1
        m = int(e[:, 1].max()) + 1 - n
        print(name, "boundaries", a, b, len(e), "users/items", n, m)
        path = root / "events.npy"
        if split == "val":
            np.save(path, e)
        else:
            np.testing.assert_array_equal(np.load(path), e)
        rows = e[a:b] if split == "val" else e[b:]
        sampler = NegativeEdgeSampler(f"tgbl-{name}")
        with z.open(f"tgbl-{name}_{split}_ns.pkl") as f:
            ns = NegativeReader(f).load()
        if ns.keys() != set(map(tuple, rows)):
            raise ValueError("Negative keys disagree with split")
        sizes = Counter(map(len, ns.values()))
        print(name, split, "rows", len(rows), "unique", len(ns), "lengths", sizes)
        sampler.eval_set[split] = ns
        ids = np.full((len(rows), max(sizes)+1), -1, dtype=np.int32)
        ids[:, 0] = rows[:, 1]
        for i in range(0, len(rows), 512):
            block = rows[i:i+512]
            negatives = sampler.query_batch(*block.T, split_mode=split)
            for j, candidates in enumerate(negatives):
                ids[i+j, 1:1+len(candidates)] = candidates
        check_catalog(rows, ids, n, m)
        np.save(root / f"{split}_ids.npy", ids)
        print(name, split, "negatives", int((ids[:, 1:] >= 0).sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=DIGESTS)
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    extract(args.name, "test" if args.test else "val")
