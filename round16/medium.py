"""Exact finite-step PPR and last-hop moments for Yelp and WikiLink."""
import argparse
import ctypes as ct
from functools import lru_cache
import fcntl
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from round13.ppr import CONFIGS, reciprocal
from round15.audit import check_moments
from round16.long import groups
from round16.protocol import OUT, cutoffs, load

NAMES = ("Yelp", "WikiLink")


@lru_cache(maxsize=1)
def engine() -> ct.CDLL:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "medium.so"
        subprocess.run([nvcc, "-std=c++17", "-O3", "-arch=sm_86", "--fmad=false",
                        "-Xcompiler=-fPIC", "-shared", str(Path(__file__).with_suffix(".cu")),
                        "-o", str(lib)], check=True)
        native = ct.CDLL(str(lib))
    native.medium_init.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_int,
                                   ct.c_double, ct.c_double]
    native.medium_init.restype = ct.c_void_p
    native.medium_run.argtypes = [ct.c_void_p] + [ct.c_int]*4 + [ct.c_void_p]*6
    native.medium_run.restype = ct.c_int
    native.medium_free.argtypes = [ct.c_void_p]
    native.medium_free.restype = None
    return native


class History:
    def __init__(self, name: str, events: np.ndarray, nodes: int, first: int):
        if (name not in NAMES or events.dtype != np.int32 or events.shape[1:] != (3,)
                or not 0 < len(events) < 2**29 or events.min() < 0
                or not events[:, :2].max() < nodes < 2**23
                or np.any(np.diff(events[:, 2]) < 0)):
            raise ValueError("Invalid history")
        self.cfg = CONFIGS[name]
        self.nodes = nodes
        self.first = first
        self.native = engine()
        self.events = np.ascontiguousarray(events)
        u, v = events[:, :2].T
        self.split = int(u.min()) if v.max() < u.min() else 0
        key = np.minimum(u, v).astype(np.int64)*nodes + np.maximum(u, v)
        order = np.argsort(key, kind="stable").astype(np.int32)
        half = (self.cfg.half_life_days or 0)*86400.
        self.handle = self.native.medium_init(self.events.ctypes.data, len(events), nodes,
                                              order.ctypes.data, first, self.cfg.restart, half)
        if not self.handle:
            raise RuntimeError("Failed to index graph on CUDA device")

    def close(self) -> None:
        if self.handle:
            self.native.medium_free(self.handle)
            self.handle = None

    def apply(self, rows: np.ndarray, ids: np.ndarray, cut: np.ndarray) -> np.ndarray:
        if (not self.handle or rows.dtype != np.int64 or rows.ndim != 1 or not len(rows)
                or rows.min() < 0 or rows.max() >= len(self.events)
                or ids.dtype != np.int32 or ids.ndim != 2 or ids.shape[0] != len(rows)
                or not 0 < ids.size < 2**29 or ids.min() < 0 or ids.max() >= self.nodes
                or cut.dtype != np.int32 or cut.shape != rows.shape or cut.min() < self.first
                or np.any(cut > self.events[rows, 2])):
            raise ValueError("Invalid query panel or cutoff")
        source = self.events[rows, 0]
        order, bounds = groups(cut, source)
        heads = order[bounds[:-1]]
        mapping = np.repeat(np.arange(len(heads), dtype=np.int32), np.diff(bounds))
        result = np.empty((*ids.shape, 3), np.float64)
        arrays = (source[heads], cut[heads], bounds.astype(np.int32), mapping, ids[order], result)
        status = self.native.medium_run(self.handle, len(heads), ids.shape[1], self.cfg.steps,
                                        int(ids.max() < self.split), *(x.ctypes.data for x in arrays))
        if status:
            raise RuntimeError("CUDA propagation failed")
        restored = np.empty_like(result)
        restored[order] = result
        check_moments(restored, self.cfg.restart*(source[:, None] == ids))
        return restored


def predict(name: str, events: np.ndarray, rows: np.ndarray, ids: np.ndarray,
            threads: int = 1) -> np.ndarray:
    """Select one GPU using CUDA_VISIBLE_DEVICES. threads is unused."""
    times = events[rows, 2]
    nodes = int(max(events[:, :2].max(), ids.max()))+1
    history = History(name, events, nodes, int(times.min()))
    try:
        return history.apply(rows, ids, times)
    finally:
        history.close()


def run(name: str, paper: bool, chunk: int) -> None:
    """Reentrant workers share the same checkpoint directory with per-part locks."""
    if chunk < 1 or (paper and name != "Yelp"):
        raise ValueError("Only Yelp has paper batches")
    events, rows, ids, mult = load(name)
    if not np.all(mult == 1):
        raise ValueError("Expected one query per test event")
    path = OUT / name
    key = "paper_flow" if paper else "test_flow"
    final = path / f"{key}.npy"
    if final.exists():
        print("Already complete", final, flush=True)
        return
    uniform = None if paper else np.load(path / "uniform_ids.npy", "r")
    if uniform is not None:
        if uniform.dtype != ids.dtype or uniform.shape != ids.shape or not np.array_equal(
                uniform[:, 0], ids[:, 0]):
            raise ValueError("Mismatched candidate panels")
    times = cutoffs(events[:, 2], int(rows[0]), 2048) if paper else events[rows, 2]
    config = CONFIGS[name]
    digest = hashlib.sha256(repr((config, chunk)).encode())
    for x in (events, ids, rows, times, uniform):
        if x is not None:
            digest.update(x)
    for code in (Path(__file__), Path(__file__).with_suffix(".cu")):
        digest.update(code.read_bytes())
    cache = path / f"{key}_parts" / digest.hexdigest()
    cache.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    shape = (len(rows), ids.shape[1] if paper else ids.shape[1]*2-1, 3)
    print(name, key, config, cache, shape, flush=True)
    todo = {i: cache / f"{i}.npy" for i in range(0, len(rows), chunk)}
    history = None
    try:
        for i, part in todo.items():
            if part.exists():
                continue
            with part.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if part.exists():
                    continue
                if history is None:
                    history = History(name, events, int(events[:, :2].max())+1, int(times[0]))
                sl = slice(i, i+chunk)
                panel = ids[sl] if paper else np.column_stack((ids[sl], uniform[sl, 1:]))
                t = time.monotonic()
                flow = history.apply(rows[sl], panel, times[sl])
                tmp = part.with_suffix(".tmp.npy")
                np.save(tmp, flow)
                tmp.replace(part)
                print(f"{name} {key} {i}:{i+len(flow)}/{len(rows)} "
                      f"MRR={reciprocal(flow[:, :101, 0]).mean():.7f} "
                      f"seconds={time.monotonic()-t:.2f} elapsed={time.monotonic()-started:.1f}",
                      flush=True)
    finally:
        if history is not None:
            history.close()
    missing = sum(not part.exists() for part in todo.values())
    if missing:
        print(name, key, missing, "other shards pending", flush=True)
        return
    with (cache / "merge.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if final.exists():
            return
        tmp = final.with_suffix(".tmp.npy")
        output = np.lib.format.open_memmap(tmp, "w+", dtype=np.float64, shape=shape)
        for i, part in todo.items():
            block = np.load(part, "r")
            if block.dtype != output.dtype or block.shape != output[i:i+chunk].shape:
                raise ValueError(f"Invalid shard {part}")
            output[i:i+chunk] = block
        output.flush()
        if not paper:
            old = OUT.parent / "round15-extra" / name
            ix = np.load(old / "test_indices.npy")
            ref = np.load(old / "test_flow.npy")
            new = output[ix, :101]
            np.testing.assert_allclose(new, ref, rtol=1e-9, atol=1e-30)
            np.testing.assert_array_equal(reciprocal(new[..., 0]), reciprocal(ref[..., 0]))
            print(name, "matched prior sample", len(ix), np.abs(new-ref).max(), flush=True)
        del output
        tmp.replace(final)
        print("Saved", final, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--chunk", type=int, default=8192)
    args = parser.parse_args()
    run(args.name, args.paper, args.chunk)
