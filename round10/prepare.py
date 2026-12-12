"""Retain up to eight supported intermediaries in the same history as round 9."""
import argparse
from pathlib import Path
import time

import numpy as np

from round5.data import ROOT
from round7.data import SIZES, folder as prior
from round9.paths import replay

LIMIT = 8


def folder(name: str = "") -> Path:
    return ROOT / "runs/round10" / name


def prepare(name: str, split: str) -> None:
    start = time.monotonic()
    old = prior(name)
    folder(name).mkdir(parents=True, exist_ok=True)
    events = np.load(old / "events.npy", mmap_mode="r")
    rows = np.load(old / f"{split}_rows.npy")
    ids = np.load(old / f"{split}_ids.npy", mmap_mode="r")
    np.testing.assert_array_equal(events[rows, 1], ids[:, 0])
    dst = folder(name) / f"{split}_paths.npy"
    tmp = dst.with_suffix(".tmp.npy")
    x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(*ids.shape, LIMIT, 16))
    replay(events, rows, int(events[:, :2].max()) + 1, ids, x, limit=LIMIT)
    x.flush()
    tmp.replace(dst)
    print(name, split, x.shape, "seconds", round(time.monotonic() - start, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=SIZES)
    parser.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    args = parser.parse_args()
    for panel in args.splits:
        prepare(args.name, panel)
