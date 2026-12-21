"""Exact finite-step PPR and final-hop statistics for review and coin."""
import argparse
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from round13.ppr import Config
from round15.audit import check_moments, reference

CONFIGS = {"review": Config(90, 0., 31, "sum"), "coin": Config(1, .9, 9, "sum")}
SEGMENT = 64


@lru_cache(maxsize=1)
def engine() -> ct.CDLL:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "flow.so"
        subprocess.run([nvcc, "-std=c++17", "-O3", "-arch=sm_86", "--fmad=false",
                        "-Xcompiler=-fPIC", "-shared", str(Path(__file__).with_suffix(".cu")),
                        "-o", str(lib)], check=True)
        native = ct.CDLL(str(lib))
    native.long_run.argtypes = [ct.c_int]*8 + [ct.c_double] + [ct.c_void_p]*10
    native.long_run.restype = ct.c_int
    return native


def index(events: np.ndarray, times: np.ndarray, nodes: int, half: float) -> tuple[np.ndarray, ...]:
    """Group both directions of each edge, retaining the event chronology inside each group."""
    cutoff = np.searchsorted(events[:, 2], times[-1], side="left")
    u, v, t = events[:cutoff].T
    key = np.minimum(u, v).astype(np.int64)*nodes + np.maximum(u, v)
    order = np.argsort(key, kind="stable")
    order = order[(u != v)[order]]
    key = key[order]
    starts = np.flatnonzero(key[1:] != key[:-1]) + 1
    ptr = np.r_[0, starts, len(key)].astype(np.int32) if len(key) else np.zeros(1, np.int32)
    pair = key[ptr[:-1]]
    del key
    stamp = t[order]
    del order
    active = np.searchsorted(times, stamp, side="right").astype(np.int32)
    # A global time factor cancels exactly under row normalization.
    weights = np.exp2((stamp.astype(np.float64) - times[-1])/half)
    left, right = (pair // nodes).astype(np.int32), (pair % nodes).astype(np.int32)
    owner = np.r_[left, right]
    nbr = np.r_[right, left]
    eid = np.tile(np.arange(len(pair), dtype=np.int32), 2)
    perm = np.argsort(owner, kind="stable")
    adj = np.column_stack((nbr[perm], eid[perm]))
    degree = np.bincount(owner, minlength=nodes)
    rows = np.r_[0, degree.cumsum()].astype(np.int32)
    chunks = (degree + SEGMENT - 1) // SEGMENT
    offsets = np.r_[0, chunks.cumsum()].astype(np.int32)
    seg_id = np.repeat(np.arange(nodes), chunks)
    first = rows[seg_id] + (np.arange(len(seg_id)) - offsets[seg_id])*SEGMENT
    segments = np.column_stack((first, np.minimum(rows[seg_id+1], first+SEGMENT))).astype(np.int32)
    return ptr, active, weights, adj, rows, segments, offsets


def predict(events: np.ndarray, rows: np.ndarray, ids: np.ndarray, cfg: Config,
            device: int = 0) -> np.ndarray:
    if (events.dtype != np.int32 or events.ndim != 2 or events.shape[1] != 3
            or not events.size or len(events) >= 2**30 or rows.dtype != np.int64
            or rows.ndim != 1 or not len(rows) or ids.ndim != 2 or ids.dtype != np.int32
            or not ids.size or ids.shape[0] != len(rows) or ids.size >= 2**29
            or rows[0] < 0 or rows[-1] >= len(events) or np.any(np.diff(rows) <= 0)
            or events.min() < 0 or ids.min() < 0 or np.any(events[1:, 2] < events[:-1, 2])):
        raise ValueError("Invalid event order or panel")
    if (cfg.aggregate != "sum" or not 0 <= cfg.restart < 1 or not 1 <= cfg.steps < 2**31
            or not cfg.half_life_days or not cfg.half_life_days > 0):
        raise ValueError("Expected sum aggregation with a positive half-life")
    half = cfg.half_life_days * 86400.
    times = events[rows, 2]
    if (times[-1]-events[0, 2])/half > 950:
        raise ValueError("Half-life too short for double precision")
    nodes = 1 + int(max(events[:, :2].max(), ids.max()))
    if nodes >= 2**31:
        raise ValueError("Node id out of range")
    layout = index(events, times, nodes, half)
    sources = np.ascontiguousarray(events[rows, 0])
    result = np.empty((*ids.shape, 3), dtype=np.float64)
    arrays = (*layout, sources, np.ascontiguousarray(ids), result)
    if any(not a.flags.c_contiguous for a in arrays):
        raise ValueError("Expected contiguous CUDA inputs")
    if len(layout[5]) == 0:
        result.fill(0)
        result[..., 0] = cfg.restart * (ids == sources[:, None])
        return result
    status = engine().long_run(device, nodes, len(layout[0])-1, len(layout[1]), len(layout[5]),
                               *ids.shape, cfg.steps, cfg.restart, *(x.ctypes.data for x in arrays))
    if status:
        raise RuntimeError("CUDA propagation failed")
    check_moments(result, cfg.restart * (ids == sources[:, None]))
    return result


def run(root: Path, graph: str, device: int) -> None:
    dest = root / "runs/round15-extra" / graph
    events = np.load(root / "runs/round7" / graph / "events.npy", mmap_mode="r")
    panels = [(np.load(dest / f"{s}_rows.npy"), np.load(dest / f"{s}_ids.npy"))
              for s in ("val", "test")]
    rows, ids = (np.concatenate(a) for a in zip(*panels, strict=True))
    np.testing.assert_array_equal(ids[:, 0], events[rows, 1])
    cfg = CONFIGS[graph]
    start = time.monotonic()
    print(graph, cfg, ids.shape, flush=True)
    values = predict(events, rows, ids, cfg, device)
    print(graph, "propagation and preparation seconds", time.monotonic()-start, flush=True)
    first = 0
    for split, (indices, candidates) in zip(("val", "test"), panels, strict=True):
        output = values[first:first+len(indices)]
        for i in (0, len(indices)//2, len(indices)-1):
            expected = reference(events, int(indices[i]), candidates[i], cfg)
            np.testing.assert_allclose(output[i], expected, rtol=1e-10, atol=1e-50)
            error = np.abs(output[i] - expected).max(axis=0)
            print(graph, split, i, "maximum errors", error.tolist(), flush=True)
        tmp = dest / f"{split}_flow.tmp.npy"
        np.save(tmp, output)
        tmp.replace(dest / f"{split}_flow.npy")
        print(graph, split, "saved", output.shape, time.monotonic()-start, flush=True)
        first += len(indices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=CONFIGS)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    run(Path(os.environ["LP_ROOT"]), args.graph, args.device)
