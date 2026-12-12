"""Score first, then apply all interactions in a timestamp bucket."""
import argparse
from collections.abc import Iterator
import time

import numpy as np

from round5.data import OUT, boundaries
from round5.history import History, WIDTH


def buckets(t: np.ndarray) -> Iterator[tuple[int, int]]:
    cuts = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1, len(t)]
    return zip(cuts[:-1], cuts[1:])


def prepare(split: str) -> None:
    e = np.load(OUT / "events.npy")
    a, b = boundaries(e[:, 2])
    nuser = int(e[:, 0].max()) + 1
    e[:, 1] -= nuser
    m = int(e[:, 1].max()) + 1
    state = History(nuser, m)
    start, end = {"train": (0, a), "val": (a, b), "test": (b, len(e))}[split]
    state.update(e[:start])
    data = e[start:end]
    if split == "train":
        ids = np.empty((len(data), 160), np.int32)
        log_w = np.empty(ids.shape, np.float32)
    else:
        ids = np.load(OUT / f"{split}_ids.npy")
        if not np.array_equal(ids[:, 0], data[:, 1] + nuser):
            raise ValueError("Mismatched query order")
        ids = np.maximum(ids - nuser, 0)
    target = OUT / f"{split}.npy"
    tmp = target.with_suffix(".tmp.npy")
    x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(*ids.shape, WIDTH))
    buf = np.empty((64, ids.shape[1], WIDTH), dtype=np.float32)
    tick = time.monotonic()
    for i, j in buckets(data[:, 2]):
        rows = data[i:j]
        if split == "train":
            state.sample(rows, ids[i:j], log_w[i:j])
        part = buf[:j-i] if j-i <= len(buf) else np.empty((j-i, ids.shape[1], WIDTH), np.float32)
        state.score(rows[:, 0], ids[i:j], int(rows[0, 2]), part)
        x[i:j] = part
        state.update(rows)
    if split == "train":
        np.save(OUT / "train_log_w.npy", log_w)
        np.save(OUT / "train_local.npy", ids)
    x.flush()
    print(split, x.shape, "seconds", round(time.monotonic() - tick, 2))
    tmp.replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "val", "test"), nargs="+")
    for name in p.parse_args().split:
        prepare(name)
