"""Build the two TGB-Seq panels without re-splitting or regenerating test candidates."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from round5.data import ROOT
from round7 import sparse
from round7.audit import audit as audit_history
from round7.data import folder
from round7.prepare import BUDGET, MODE
from round8.prepare import prepare as build_features
from round9.audit import audit as audit_records
from round9.prepare import prepare as build_records
from round11.train import NEW

HASHES = {
    "Flickr.csv": "92b41638c4b495aea906865ec8dca2c6e85565e510b1feecba221f877b09587c",
    "Flickr_test_ns.npy": "f333508e1f82ac76088ed9663ac735b7f864e3a2d91532734c0bb04ecf3f5d02",
    "YouTube.csv": "2fa565f05474e79fe13d567f7ff2ffa70a1097c2eaace9c773ec5968dc5ee1ee",
    "YouTube_test_ns.npy": "43f3c909f7e612debe4a5b04291763c52177a56283a2fe5f557968706cdf01dd",
}


def checked(filename: str) -> Path:
    path = ROOT / "data/seq" / filename
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != HASHES[filename]:
        raise ValueError(f"Unexpected TGB-Seq file {filename}")
    return path


def split_bounds(events: np.ndarray, labels: np.ndarray) -> tuple[int, int]:
    if (labels.shape != (len(events),) or events.shape != (len(events), 3)
            or not np.array_equal(np.unique(labels), [0, 1, 2]) or np.any(labels[1:] < labels[:-1])
            or np.any(events < 0) or np.any(events[1:, 2] < events[:-1, 2])):
        raise ValueError("Invalid TGB-Seq stream or official splits")
    a, b = np.searchsorted(labels, [1, 2])
    if any(events[i-1, 2] >= events[i, 2] for i in (a, b)):
        raise ValueError("Timestamp split across partitions")
    return int(a), int(b)


def official_candidates(events: np.ndarray, start: int, negatives: np.ndarray) -> np.ndarray:
    if (not 0 <= start < len(events) or negatives.shape != (len(events)-start, 100)
            or negatives.dtype.kind not in "iu"
            or negatives.min() < events[:, 1].min() or negatives.max() > events[:, 1].max()):
        raise ValueError("Invalid TGB-Seq test negatives")
    if np.any(negatives == events[start:, 1:2]):
        raise ValueError("Positive occurs in its own negative list")
    # Repeated negatives in the official lists retain their original positions.
    ids = np.empty((len(negatives), 101), dtype=np.int32)
    ids[:, 0] = events[start:, 1]
    ids[:, 1:] = negatives
    return ids


def prepare(name: str) -> None:
    data = pd.read_csv(checked(f"{name}.csv"))
    raw = data[["src", "dst", "time"]].to_numpy()
    events = np.ascontiguousarray(raw, dtype=np.int32)
    np.testing.assert_array_equal(events, raw)
    a, b = split_bounds(events, data["split"].to_numpy())
    print(name, "train/val/test", a, b-a, len(events)-b)
    root = folder(name)
    root.mkdir(parents=True, exist_ok=True)
    weights = np.ones(len(events), np.float32)
    n = int(events[:, :2].max()) + 1
    np.save(root / "events.npy", events)
    np.save(root / "weights.npy", weights)
    for split in ("train", "test"):
        if split == "train":
            times = events[:a, 2]
            cut = int(np.searchsorted(times, times[int(.6*a)], side="right"))
            take = np.random.default_rng(1207).choice(a-cut, BUDGET["review"], replace=False)
            rows = np.sort(take).astype(np.int64) + cut
            ids = np.empty((len(rows), 101), np.int32)
            dst = events[:a, 1]
            sparse.sample(events, rows, cut, n, int(dst.min()), int(dst.max()), ids)
            if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
                raise ValueError("Duplicate training candidate")
        else:
            cut = a
            rows = np.arange(b, len(events), dtype=np.int64)
            neg = np.load(checked(f"{name}_test_ns.npy"), mmap_mode="r")
            ids = official_candidates(events, b, neg)
            np.testing.assert_array_equal(ids[:, 1:], neg)
            print(name, "official positive collisions", int((ids[:, :1] == neg).sum()),
                  "lists with repeated negatives", int((np.diff(np.sort(ids[:, 1:]), axis=1)
                                                         == 0).any(axis=1).sum()))
            np.save(root / "test_mult.npy", np.ones(len(rows), np.int32))
        np.testing.assert_array_equal(ids[:, 0], events[rows, 1])
        np.save(root / f"{split}_ids.npy", ids)
        np.save(root / f"{split}_rows.npy", rows)
        final = root / f"{split}_x.npy"
        tmp = final.with_suffix(".tmp.npy")
        x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(*ids.shape, 64))
        # Only the task-independent first 32 columns are carried into Base.
        sparse.replay(events, weights, rows, cut, n, MODE["coin"], ids, x.view(np.uint16))
        x.flush()
        del x
        tmp.replace(final)
        audit_history(name, split)
        build_features(name, split)
        build_records(name, split)
        audit_records(name, split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NEW)
    prepare(parser.parse_args().name)
