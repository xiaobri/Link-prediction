"""Read TGB v2 event streams, preserving shared, interleaved source/destination IDs."""
import argparse
import hashlib
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from round5.data import ROOT, NegativeReader, boundaries

SIZES = {"review": 100, "coin": 20, "flight": 20}
DIGESTS = {
    "review": "01336972bc684a15494211b5b8b34eb889510ab51d9d3d78edbaa3af11f1dafb",
    "coin": "64887fa5548cea21d57a5d6e7d4acba28673ccf9017f8db30156d9dad5a1e100",
    "flight": "673ed605256f7a80945e28023a6b75e1855f0782859de577868856865b50fea9",
}


def folder(name: str) -> Path:
    return ROOT / "runs/round7" / name


def archive(name: str) -> zipfile.ZipFile:
    path = ROOT / f"data/tgb/tgbl-{name}-v2.zip"
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            sha.update(part)
    if sha.hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected archive for {name}")
    return zipfile.ZipFile(path)


def stream(z: zipfile.ZipFile, name: str) -> None:
    root = folder(name)
    root.mkdir(parents=True, exist_ok=True)
    node_ids = {}
    chunks, values = [], []
    flight = name == "flight"
    with z.open(f"tgbl-{name}_edgelist_v2.csv") as f:
        for frame in pd.read_csv(f, skiprows=1, header=None, usecols=range(3 if flight else 4),
                                 dtype={0: np.int64, 1: str, 2: str}, na_filter=False,
                                 chunksize=1_000_000):
            # Factorize per chunk, then update a single global table in order of appearance.
            codes, labels = pd.factorize(frame[[1, 2]].to_numpy().reshape(-1), sort=False)
            remap = np.fromiter((node_ids.setdefault(k, len(node_ids)) for k in labels),
                                dtype=np.int32, count=len(labels))
            part = np.empty((len(frame), 3), np.int32)
            part[:, :2] = remap[codes].reshape(-1, 2)
            part[:, 2] = frame[0].to_numpy()
            if not np.array_equal(part[:, 2], frame[0]):
                raise ValueError("Invalid timestamp")
            chunks.append(part)
            if not flight:
                w = frame[3].to_numpy(dtype=np.float64)
                w[w == 0] = 1
                values.append(np.log2(w).astype(np.float32))
    e = np.concatenate(chunks)
    w = np.ones(len(e), np.float32) if flight else np.concatenate(values)
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite weight")
    a, b = boundaries(e[:, 2])
    print(name, "nodes", len(node_ids), "boundaries", a, b, len(e), "time", e[0, 2], e[-1, 2])
    np.save(root / "events.npy", e)
    np.save(root / "weights.npy", w)


def compress(e: np.ndarray, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """Group exactly equal triples. All have one official negative list and one history."""
    u, d, t = e[start:stop].T
    order = np.lexsort((d, u, t))
    ordered = e[order + start]
    cuts = np.r_[0, np.flatnonzero((ordered[1:] != ordered[:-1]).any(axis=1))+1, len(order)]
    return order[cuts[:-1]] + start, np.diff(cuts).astype(np.int32)


def check_ids(rows: np.ndarray, ids: np.ndarray, n_nodes: int) -> None:
    """Check in blocks, including positives of all other simultaneous same-source queries."""
    if ids.min() < 0 or ids.max() >= n_nodes:
        raise ValueError("Invalid node")
    np.testing.assert_array_equal(ids[:, 0], rows[:, 1])
    group = np.r_[0, np.cumsum((rows[1:, 0] != rows[:-1, 0]) | (rows[1:, 2] != rows[:-1, 2]))]
    for i in range(0, len(ids), 32768):
        part = ids[i:i+32768]
        ordered = np.sort(part, axis=1)
        if np.any(ordered[:, 1:] == ordered[:, :-1]):
            raise ValueError("Duplicate candidate in list")
        g = group[i:i+len(part)]
        lo, hi = np.searchsorted(group, [g[0], g[-1]+1])
        truth = group[lo:hi]*n_nodes + rows[lo:hi, 1]
        keys = g[:, None]*n_nodes + part[:, 1:]
        pos = np.searchsorted(truth, keys).clip(max=len(truth)-1)
        if np.any(truth[pos] == keys):
            raise ValueError("Negative collides with simultaneous positive")


def official(z: zipfile.ZipFile, name: str, split: str) -> None:
    from tgb.linkproppred.negative_sampler import NegativeEdgeSampler
    root = folder(name)
    e = np.load(root / "events.npy", mmap_mode="r")
    a, b = boundaries(e[:, 2])
    start, end = (a, b) if split == "val" else (b, len(e))
    rows, mult = compress(e, start, end)
    assert int(mult.sum()) == end-start
    print(name, split, "queries", end-start, "distinct", len(rows))
    sampler = NegativeEdgeSampler(f"tgbl-{name}")
    with z.open(f"tgbl-{name}_{split}_ns_v2.pkl") as f:
        ns = NegativeReader(f).load()
    print(name, split, "official keys", len(ns))
    if len(ns) != len(rows):
        raise ValueError("Official key count mismatch")
    sampler.eval_set[split] = ns
    ids = np.empty((len(rows), 1+SIZES[name]), np.int32)
    ids[:, 0] = e[rows, 1]
    for i in range(0, len(rows), 4096):
        block = e[rows[i:i+4096]]
        ids[i:i+len(block), 1:] = sampler.query_batch(*block.T, split_mode=split)
    check_ids(e[rows], ids, int(e[:, :2].max())+1)
    np.save(root / f"{split}_rows.npy", rows)
    np.save(root / f"{split}_mult.npy", mult)
    np.save(root / f"{split}_ids.npy", ids)
    print(name, split, "verified", len(ids), "x", ids.shape[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=SIZES)
    p.add_argument("stages", choices=["stream", "val", "test"], nargs="+")
    args = p.parse_args()
    with archive(args.name) as z:
        for stage in args.stages:
            if stage == "stream":
                stream(z, args.name)
            else:
                official(z, args.name, stage)
