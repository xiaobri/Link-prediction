"""Joint Taobao propagation for strict prefixes and timestamp-aligned paper batches."""

import argparse
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from round16.protocol import OUT, cutoffs, load


@lru_cache(maxsize=2)
def engine(tail: bool = False) -> ct.CDLL:
    path = Path(__file__).with_name("taobao_tail.cpp" if tail else "taobao.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "engine.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-Wall",
                "-Wextra",
                "-ffp-contract=off",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(path),
                "-o",
                str(lib),
            ],
            check=True,
        )
        dll = ct.CDLL(str(lib))
    dll.score.argtypes = (
        [ct.c_void_p] * 2 + [ct.c_int] * 6 + [ct.c_void_p] + [ct.c_int] * 2 + [ct.c_void_p] * 2
    )
    dll.score.restype = ct.c_int
    return dll


def predict(
    events: np.ndarray,
    first: int,
    ids: np.ndarray,
    original: int,
    boundaries: np.ndarray,
    threads: int,
    tail: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    events = np.ascontiguousarray(events, dtype=np.int32)
    bounds = np.ascontiguousarray(boundaries, dtype=np.int32)
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    stop = first + len(ids)
    dst = int(events[:, 0].min())
    if (
        events.ndim != 2
        or events.shape[1] != 3
        or events.min() < 0
        or ids.ndim != 2
        or not 1 <= original <= ids.shape[1]
        or ids.min() < 0
        or ids.max() >= dst
        or events[:, 1].max() >= dst
        or not 0 < first < stop <= len(events)
        or bounds.ndim != 1
        or bounds[0] != first
        or bounds[-1] != stop
        or threads < 1
        or np.any(np.diff(bounds) <= 0)
        or np.any(np.diff(events[:, 2]) < 0)
        or np.any(events[bounds[:-1] - 1, 2] == events[bounds[:-1], 2])
        or (not tail and events[stop - 1, 2] - events[0, 2] > 100 * 86400)
    ):
        raise ValueError("Invalid bipartite panel or clock")
    output = np.empty((*ids.shape, 3), np.float64)
    paper = np.empty((len(ids), original, 3), np.float64)
    status = engine(tail).score(
        events.ctypes.data,
        ids.ctypes.data,
        ids.shape[1],
        original,
        int(events[:, 0].max()) + 1,
        dst,
        first,
        stop,
        bounds.ctypes.data,
        len(bounds) - 1,
        threads,
        output.ctypes.data,
        paper.ctypes.data,
    )
    if status:
        raise RuntimeError(f"Native scorer returned {status}")
    return output, paper


def run(threads: int, chunk: int, worker: int, workers: int) -> None:
    root = OUT / "Taobao"
    events, rows, old, _ = load("Taobao")
    new = np.load(root / "uniform_ids.npy", mmap_mode="r")
    first = int(rows[0])
    times = events[:, 2]
    cuts = cutoffs(times, first, 2048)
    edges = np.r_[first, np.flatnonzero(np.diff(cuts)) + 1 + first, len(events)]
    # Keep the whole batch containing the first extreme timestamp in extended precision.
    end = int(
        np.searchsorted(edges, np.searchsorted(times, times[0] + 100 * 86400), side="right") - 1
    )
    jobs = [(i, min(end, i + chunk), False) for i in range(0, end, chunk)]
    if end < len(edges) - 1:
        jobs.append((end, len(edges) - 1, True))
    started = time.monotonic()
    for i, (a, b, tail) in enumerate(jobs):
        if worker >= 0 and i % workers != worker:
            continue
        lo, hi = int(edges[a] - first), int(edges[b] - first)
        paths = [root / f"{name}_{lo}_{hi}.npy" for name in ("test", "paper")]
        if all(p.exists() for p in paths):
            continue
        print("Scoring", lo, hi, "long double", tail, flush=True)
        ids = np.column_stack((old[lo:hi], new[lo:hi, 1:]))
        result = predict(events, first + lo, ids, old.shape[1], edges[a : b + 1], threads, tail)
        for path, value in zip(paths, result):
            if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1 + 1e-10:
                raise ArithmeticError("Invalid score")
            temp = path.with_suffix(".tmp.npy")
            np.save(temp, value)
            temp.replace(path)
        print("Completed", hi, time.monotonic() - started, flush=True)
    if worker >= 0:
        return
    for name, width in (("test", 201), ("paper", 101)):
        temp = root / f"{name}_flow.tmp.npy"
        joined = np.lib.format.open_memmap(
            temp, mode="w+", dtype="float64", shape=(len(rows), width, 3)
        )
        for a, b, _ in jobs:
            lo, hi = int(edges[a] - first), int(edges[b] - first)
            joined[lo:hi] = np.load(root / f"{name}_{lo}_{hi}.npy", mmap_mode="r")
        del joined
        temp.replace(root / f"{name}_flow.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=92)
    parser.add_argument("--chunk", type=int, default=150)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--worker", type=int, default=-1)
    args = parser.parse_args()
    run(args.threads, args.chunk, args.worker, args.workers)
