"""Rebuild every graph with the same clocks, path features and input layout."""
import argparse
from pathlib import Path
import time

import numpy as np

from round5.data import ROOT
from round7.data import SIZES, folder as prior
from round8.memory import replay


def folder(name: str = "") -> Path:
    return ROOT / "runs/round8" / name


def prepare(name: str, split: str) -> None:
    start = time.monotonic()
    root = prior(name)
    folder(name).mkdir(parents=True, exist_ok=True)
    e = np.load(root / "events.npy", mmap_mode="r")
    if (np.diff(e[:, 2]) < 0).any():
        raise ValueError("Events must be sorted")
    w = np.load(root / "weights.npy", mmap_mode="r")
    rows = np.load(root / f"{split}_rows.npy")
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
    np.testing.assert_array_equal(e[rows, 1], ids[:, 0])
    # Only columns 0..31 of the old panel are read, which have identical definitions.
    old = np.load(root / f"{split}_x.npy", mmap_mode="r")
    dst = folder(name) / f"{split}_x.npy"
    tmp = dst.with_suffix(".tmp.npy")
    x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(*ids.shape, 128))
    replay(e, w, rows, int(e[:, :2].max())+1, ids, old.view(np.uint16), x.view(np.uint16))
    x.flush()
    tmp.replace(dst)
    print(name, split, x.shape, "seconds", round(time.monotonic()-start, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=SIZES)
    p.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    args = p.parse_args()
    for panel in args.splits:
        prepare(args.name, panel)
