"""Replay strict histories; sampled query budgets do not truncate graph memory."""
import argparse
import time

import numpy as np

from round7 import sparse
from round7.data import SIZES, boundaries, folder

MODE = {"review": 0, "coin": 1, "flight": 2}
BUDGET = {"review": 131072, "coin": 262144, "flight": 262144}


def prepare(name: str, split: str) -> None:
    tick = time.monotonic()
    root = folder(name)
    e = np.load(root / "events.npy", mmap_mode="r")
    w = np.load(root / "weights.npy", mmap_mode="r")
    n = int(e[:, :2].max()) + 1
    a, b = boundaries(e[:, 2])
    if split == "train":
        cut = int(np.searchsorted(e[:a, 2], e[int(.6*a), 2], side="right"))
        rows = np.sort(np.random.default_rng(1207).choice(a-cut, BUDGET[name], replace=False)) + cut
        ids = np.empty((len(rows), SIZES[name]+1), np.int32)
        sparse.sample(e, rows, cut, n, int(e[:, 1].min()), int(e[:, 1].max()), ids)
        if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
            raise AssertionError("Duplicate training target")
        np.save(root / "train_rows.npy", rows)
        np.save(root / "train_ids.npy", ids)
    else:
        cut = a
        rows = np.load(root / f"{split}_rows.npy")
        ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
        start, stop = (a, b) if split == "val" else (b, len(e))
        if rows.min() < start or rows.max() >= stop:
            raise ValueError("Out of split")
    np.testing.assert_array_equal(e[rows, 1], ids[:, 0])
    print(name, split, "ids", ids.shape, "reference prefix", cut, "nodes", n)
    final = root / f"{split}_x.npy"
    tmp = final.with_suffix(".tmp.npy")
    x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(*ids.shape, 64))
    sparse.replay(e, w, rows, cut, n, MODE[name], ids, x.view(np.uint16))
    x.flush()
    tmp.replace(final)
    print(name, split, "seconds", round(time.monotonic()-tick, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=SIZES)
    p.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    args = p.parse_args()
    for panel in args.splits:
        prepare(args.name, panel)
