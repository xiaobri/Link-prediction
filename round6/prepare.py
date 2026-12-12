"""Build causal feature panels in parallel. Each worker replays its own past prefix."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from round5.data import boundaries
from round5.history import History
from round6.data import DIGESTS, folder

QUERIES = 110232
CANDIDATES = 128


def local_stream(root: Path) -> tuple[np.ndarray, int, int]:
    e = np.load(root / "events.npy")
    n = int(e[:, 0].max()) + 1
    e[:, 1] -= n
    return e, n, int(e[:, 1].max()) + 1


def groups(e: np.ndarray, rows: np.ndarray) -> tuple:
    times = e[:, 2].copy()
    query_times = times[rows]
    cuts = np.r_[0, np.flatnonzero(np.diff(query_times)) + 1, len(rows)]
    starts = np.searchsorted(times, query_times[cuts[:-1]], side="left")
    stops = np.searchsorted(times, query_times[cuts[:-1]], side="right")
    return zip(cuts[:-1], cuts[1:], starts, stops)


def exclude_simultaneous(ids: np.ndarray, log_w: np.ndarray, m: int,
                         other: set[int]) -> None:
    """Remove other simultaneous positives and adjust the residual pool size."""
    if not other:
        return
    mask = np.isin(ids, list(other))
    fixed = (log_w == 0) & ~mask
    random = (log_w > 0) & ~mask
    if not random.any() or mask[0]:
        raise ValueError("No valid residual sample")
    log_w[mask] = -np.inf
    log_w[random] = np.log((m - len(other) - fixed.sum()) / random.sum())


def sample(root: Path, e: np.ndarray, rows: np.ndarray, n: int, m: int) -> None:
    state = History(n, m)
    ids = np.empty((len(rows), CANDIDATES), np.int32)
    log_w = np.empty(ids.shape, np.float32)
    prev = 0
    for i, j, start, stop in groups(e, rows):
        state.update(e[prev:start])
        prev = start
        selected = e[rows[i:j]]
        state.sample(selected, ids[i:j], log_w[i:j])
        if stop-start > 1:
            block = e[start:stop]
            for k, (u, d, _) in enumerate(selected, start=i):
                other = set(block[block[:, 0] == u, 1]) - {d}
                exclude_simultaneous(ids[k], log_w[k], m, other)
    np.save(root / "train_ids.npy", ids + n)
    np.save(root / "train_log_w.npy", log_w)


def worker(job: tuple) -> int:
    root, split, kind, left, right, path = job
    torch.set_num_threads(1)
    e, n, m = local_stream(root)
    if kind == "base":
        state = History(n, m)
    else:
        from round6.patterns import Patterns
        state = Patterns(n, m)
    rows = np.load(root / f"{split}_rows.npy")[left:right]
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")[left:right]
    out = np.load(path, mmap_mode="r+")[left:right]
    buf = np.empty((256, ids.shape[1], out.shape[2]), np.float32)
    prev = head = 0
    for i, j, start, _ in groups(e, rows):
        if j - head > len(buf):
            out[head:i] = torch.from_numpy(buf[:i-head]).half().numpy()
            head = i
        if j - i > len(buf):
            raise ValueError("Unexpected timestamp block size")
        state.update(e[prev:start])
        prev = start
        batch = e[rows[i:j]]
        dest = np.maximum(ids[i:j] - n, 0)
        state.score(batch[:, 0], dest, int(batch[0, 2]), buf[i-head:j-head])
    out[head:] = torch.from_numpy(buf[:len(out)-head]).half().numpy()
    return len(rows)


def build(name: str, split: str, kind: str, workers: int) -> None:
    tick = time.monotonic()
    root = folder(name)
    e, n, m = local_stream(root)
    a, b = boundaries(e[:, 2])
    if split == "train":
        rows = np.sort(np.random.default_rng(914).choice(a, QUERIES, replace=False))
        if kind == "base":
            sample(root, e, rows, n, m)
    else:
        rows = np.arange(a, b) if split == "val" else np.arange(b, len(e))
    if kind == "base":
        np.save(root / f"{split}_rows.npy", rows)
    else:
        np.testing.assert_array_equal(np.load(root / f"{split}_rows.npy"), rows)
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
    np.testing.assert_array_equal(ids[:, 0], e[rows, 1] + n)
    width = 88 if kind == "base" else 40
    target = root / f"{split}_{kind}.npy"
    path = target.with_suffix(".tmp.npy")
    panel = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(*ids.shape, width))
    del panel
    cuts = np.linspace(0, len(rows), workers+1, dtype=int)
    jobs = [(root, split, kind, i, j, path) for i, j in zip(cuts[:-1], cuts[1:])]
    print(name, split, kind, "start", ids.shape, "workers", workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        count = sum(pool.map(worker, jobs))
    if count != len(rows):
        raise RuntimeError("Incomplete replay")
    path.replace(target)
    print(name, split, kind, count, "seconds", round(time.monotonic()-tick, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=DIGESTS)
    p.add_argument("kind", choices=["base", "patterns"])
    p.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    for split in args.splits:
        build(args.name, split, args.kind, args.workers)
