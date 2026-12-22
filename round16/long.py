"""Complete TGB review and coin PPR, sharing work across identical snapshots and sources."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import shutil
import subprocess
import tempfile
import time

import numpy as np

from round13.ppr import Config
from round15.audit import check_moments
from round15.long import CONFIGS, index


@lru_cache(maxsize=1)
def engine() -> ct.CDLL:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "grouped.so"
        subprocess.run([nvcc, "-std=c++17", "-O3", "-arch=sm_86", "--fmad=false",
                        "-Xcompiler=-fPIC", "-shared", str(Path(__file__).with_suffix(".cu")),
                        "-o", str(path)], check=True)
        native = ct.CDLL(str(path))
    native.grouped_run.argtypes = [ct.c_int]*10 + [ct.c_double] + [ct.c_void_p]*12
    native.grouped_run.restype = ct.c_int
    return native


def batch_cutoffs(stamps: np.ndarray, first: int, rows: np.ndarray, size: int) -> np.ndarray:
    """Cut the original test suffix into at-least-size batches without breaking ties."""
    if (not 0 < first < len(stamps) or stamps[first-1] >= stamps[first] or size < 1
            or np.any(stamps[1:] < stamps[:-1]) or rows.min() < first or rows.max() >= len(stamps)):
        raise ValueError("Invalid test suffix")
    suffix = np.ascontiguousarray(stamps[first:])
    cut = np.empty_like(suffix)
    start = 0
    while start < len(suffix):
        last = min(len(suffix), start + size) - 1
        end = int(np.searchsorted(suffix, suffix[last], side="right"))
        cut[start:end] = suffix[start]
        start = end
    return cut[rows-first]


def groups(cut: np.ndarray, src: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map each (snapshot, source) to contiguous lists. Restore the input order at the end."""
    order = np.lexsort((src, cut))
    times, source = cut[order], src[order]
    boundary = (times[1:] != times[:-1]) | (source[1:] != source[:-1])
    return order, np.r_[0, np.flatnonzero(boundary)+1, len(order)]


def separate_roles(events: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Shift destination labels consistently in events and all candidate lists."""
    offset = int(events[:, 0].max()) + 1
    if (events.dtype != np.int32 or ids.dtype != np.int32
            or max(int(events[:, 1].max()), int(ids.max())) + offset >= 2**31 - 1):
        raise ValueError("Invalid node namespace")
    history = events.copy()
    history[:, 1] += offset
    return history, ids + offset, offset


def grouped(events: np.ndarray, rows: np.ndarray, ids: np.ndarray, cfg: Config, cut: np.ndarray,
            devices: list[int], chunk: int, output: np.ndarray, cache: Path | None = None,
            split: int = 0) -> None:
    """Propagate finite-step PPR at the supplied cutoffs, retaining original event times."""
    if (events.dtype != np.int32 or events.shape[1:] != (3,) or not len(events)
            or len(events) >= 2**30 or np.any(events[1:, 2] < events[:-1, 2]) or events.min() < 0
            or rows.ndim != 1 or not len(rows) or rows.dtype != np.int64 or rows.min() < 0
            or rows.max() >= len(events) or len(rows) >= 2**30 or cut.shape != rows.shape
            or ids.dtype != np.int32 or ids.ndim != 2 or not ids.size or len(ids) != len(rows)
            or ids.min() < 0 or np.any(cut > events[rows, 2]) or not devices
            or len(set(devices)) != len(devices) or chunk < 1
            or output.shape != (*ids.shape, 3) or output.dtype != np.float64):
        raise ValueError("Invalid panel, schedule or output array")
    if (cfg.aggregate != "sum" or not 0 <= cfg.restart < 1 or not 1 <= cfg.steps < 2**31
            or not cfg.half_life_days or not cfg.half_life_days > 0):
        raise ValueError("Expected sum aggregation with a positive half-life")
    half = cfg.half_life_days * 86400.
    if (cut.max()-events[0, 2])/half > 950:
        raise ValueError("Unsafe floating point range")
    nodes = 1 + int(max(events[:, :2].max(), ids.max()))
    if nodes >= 2**31:
        raise ValueError("Invalid node count")
    if split and (cfg.restart or cfg.steps % 2 == 0 or events[:, 0].max() >= split
                  or events[:, 1].min() < split or ids.min() < split):
        raise ValueError("Alternating propagation requires disjoint roles and odd zero-restart walks")
    source = events[rows, 0]
    order, bounds = groups(cut, source)
    heads = order[bounds[:-1]]
    src = source[heads]
    layout = index(events, cut[heads], nodes, half)
    if not len(layout[5]):
        output.fill(0)
        output[..., 0] = (ids == source[:, None]) * cfg.restart
        return
    print("lists", ids.shape, "groups", len(heads), "nodes", nodes, "pairs", len(layout[0])-1,
          "devices", devices, flush=True)
    if cache is not None:
        digest = hashlib.sha256(repr((cfg, chunk, ids.shape, split)).encode())
        for data in (events, rows, cut, ids):
            digest.update(np.ascontiguousarray(data))
        for code in (Path(__file__), Path(__file__).with_suffix(".cu"),
                     Path(__file__).parents[1] / "round15/long.cu",
                     Path(__file__).parents[1] / "round15/long.py"):
            digest.update(code.read_bytes())
        cache = cache / digest.hexdigest()
        cache.mkdir(exist_ok=True, parents=True)

    native = engine()
    jobs = SimpleQueue()
    for start in range(0, len(heads), chunk):
        jobs.put(start)
    started = time.monotonic()

    def worker(device: int) -> None:
        while True:
            try:
                start = jobs.get_nowait()
            except Empty:
                return
            stop = min(start+chunk, len(heads))
            pos = order[bounds[start]:bounds[stop]]
            offsets = (bounds[start:stop+1]-bounds[start]).astype(np.int32)
            part = ids[pos]
            if part.size >= 2**26:
                raise ValueError("Too many candidates in a single chunk")
            key = cache / f"{start}.npy" if cache else None
            if key and key.exists():
                flow = np.load(key, mmap_mode="r")
                if flow.shape != (*part.shape, 3) or flow.dtype != np.float64:
                    raise ValueError("Invalid partial result")
            else:
                group = np.repeat(np.arange(stop-start, dtype=np.int32), np.diff(offsets))
                flow = np.empty((*part.shape, 3), dtype=np.float64)
                arrays = (*layout, src[start:stop], offsets, group, part, flow)
                if any(not a.flags.c_contiguous for a in arrays):
                    raise ValueError("Noncontiguous input")
                status = native.grouped_run(device, nodes, len(layout[0])-1, len(layout[1]),
                                            len(layout[5]), start, stop-start, ids.shape[1],
                                            cfg.steps, split, cfg.restart,
                                            *(a.ctypes.data for a in arrays))
                if status:
                    raise RuntimeError("CUDA propagation failed")
            check_moments(flow, cfg.restart * (source[pos, None] == part))
            if key and not key.exists():
                tmp = key.with_suffix(".tmp.npy")
                np.save(tmp, flow)
                tmp.replace(key)
            output[pos] = flow
            print(f"device={device} groups={start}:{stop}/{len(heads)} "
                  f"elapsed={time.monotonic()-started:.2f}s", flush=True)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(worker, devices))


def run(root: Path, graph: str, devices: list[int], paper: bool, uniform: bool, chunk: int,
        roles: bool = False) -> None:
    from round7.data import SIZES, compress
    if paper and (graph != "coin" or uniform):
        raise ValueError("Paper batches are for coin with official candidates only")
    if roles and (graph != "review" or not uniform):
        raise ValueError("Separate roles are a review diagnostic with both sets of candidates")
    old = root / "runs/round7" / graph
    dest = root / "runs/round16" / graph
    dest.mkdir(exist_ok=True, parents=True)
    final = dest / ("role_flow.npy" if roles else "paper_flow.npy" if paper else "test_flow.npy")
    if final.exists():
        raise FileExistsError(final)
    events, rows, ids, mult = [np.load(old / f"{name}.npy", mmap_mode="r")
                               for name in ("events", "test_rows", "test_ids", "test_mult")]
    first = len(events) - int(mult.sum())
    expected, counts = compress(events, first, len(events))
    np.testing.assert_array_equal(rows, expected)
    np.testing.assert_array_equal(mult, counts)
    np.testing.assert_array_equal(ids[:, 0], events[rows, 1])
    if ids.shape != (len(rows), SIZES[graph]+1) or events[first-1, 2] >= events[first, 2]:
        raise ValueError("Invalid official test panel")
    if uniform:
        extra = np.load(dest / "uniform_ids.npy", mmap_mode="r")
        if extra.shape != (len(rows), 101) or extra.dtype != np.int32:
            raise ValueError("Invalid additional candidate panel")
        np.testing.assert_array_equal(extra[:, 0], ids[:, 0])
        ids = np.concatenate((ids, extra[:, 1:]), axis=1)
    cut = batch_cutoffs(events[:, 2], first, rows, 2048) if paper else events[rows, 2]
    split = 0
    if roles:
        events, ids, split = separate_roles(events, ids)
        np.testing.assert_array_equal(events[rows, 1], ids[:, 0])
        print("destination offset", split, flush=True)
    print(graph, final, CONFIGS[graph], "test events", mult.sum(), "snapshots", len(np.unique(cut)),
          flush=True)
    tmp = final.with_suffix(".tmp.npy")
    output = np.lib.format.open_memmap(tmp, "w+", dtype=np.float64, shape=(*ids.shape, 3))
    grouped(events, rows, ids, CONFIGS[graph], cut, devices, chunk, output,
            dest / (final.stem + "_parts"), split)
    output.flush()
    del output
    tmp.replace(final)
    print("saved", final, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=CONFIGS)
    parser.add_argument("--devices", type=int, nargs="+", default=[0])
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--uniform", action="store_true")
    parser.add_argument("--roles", action="store_true")
    parser.add_argument("--chunk", type=int)
    args = parser.parse_args()
    run(Path(os.environ["LP_ROOT"]), args.graph, args.devices, args.paper, args.uniform,
        args.chunk or (4096 if args.graph == "review" else 16384), args.roles)
