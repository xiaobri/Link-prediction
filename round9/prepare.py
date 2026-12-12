"""Build the same four sparse path records per candidate on each graph."""
import argparse
from pathlib import Path
import time

import numpy as np

from round5.data import ROOT
from round7.data import SIZES, folder as prior
from round9.paths import replay


def folder(name: str = "") -> Path:
    return ROOT / "runs/round9" / name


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
    x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(*ids.shape, 4, 16))
    replay(events, rows, int(events[:, :2].max()) + 1, ids, x)
    x.flush()
    tmp.replace(dst)
    print(name, split, x.shape, "seconds", round(time.monotonic() - start, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=SIZES)
    p.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    args = p.parse_args()
    for panel in args.splits:
        prepare(args.name, panel)
